#!/usr/bin/env python3
"""Stage-2 training engine, aligned tabular preprocessing, and split-conformal calibration."""

import copy
import csv
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from thermopro.models import AlloyProGFM_v6, ThermoNet_v6
from thermopro.batch_utils import (
    seed_everything,
    get_tensor_bank,
    slice_bank,
    split_train_val_by_group,
    build_epoch_batches,
)

torch.set_float32_matmul_precision("high")
BASE_DIR = Path(__file__).resolve().parent.parent
_CUDNN_CHECKED = False


def _ensure_cudnn_ok(device: str):
    global _CUDNN_CHECKED
    if _CUDNN_CHECKED or "cuda" not in str(device):
        return
    try:
        g = nn.GRU(16, 16, batch_first=True).to(device)
        _ = g(torch.zeros(2, 2, 16, device=device))
    except RuntimeError:
        torch.backends.cudnn.enabled = False
    _CUDNN_CHECKED = True


# Exclude test-temperature columns (strict causality for Suite 4D!) and raw unbounded proc_n_steps (length invariance for 4G!)
EXCLUDED_RT_COLS = {
    "test_temp_C", "test_homologous_T", "test_tau_hot", "test_tau_cryo", "proc_n_steps",
}

_THERMO_BANK_CACHE = {}
_RAW_PHYS_RT_CACHE = {}


def load_raw_phys_rt_matrix(meta, csv_path: Path = None):
    """Load RT-causal composition + process-intensity + test-mode descriptors (ZERO test-T, log1p proc_cnt_*)."""
    if csv_path is None:
        csv_path = BASE_DIR / "data/alloyproc/tabular_features_v6.csv"
    key = str(csv_path)
    if key in _RAW_PHYS_RT_CACHE:
        return _RAW_PHYS_RT_CACHE[key]
    rt_cols = [c for c in meta["feature_cols"] if c not in EXCLUDED_RT_COLS]
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        col_idx = [header.index(c) for c in rt_cols]
        rows = [[float(r[j]) if r[j] != "" else 0.0 for j in col_idx] for r in reader]
    X = np.nan_to_num(np.asarray(rows, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    for j, c in enumerate(rt_cols):
        if c.startswith("proc_cnt_"):
            X[:, j] = np.log1p(np.clip(X[:, j], 0.0, 10.0))
    _RAW_PHYS_RT_CACHE[key] = (X, rt_cols)
    return X, rt_cols


def fit_transform_hybrid_ple_fourier(X_all: np.ndarray, tr_idx, n_bins: int = 8) -> np.ndarray:
    """
    Strictly leak-free hybrid numerical encoding fitted ONLY on tr_idx:
      1. Compact Piecewise Linear Encoding (PLE-8, bounded [0,1], tree-like threshold resolution!)
      2. Standardized Linear + Fixed Low-Freq Fourier (0.5, 1.0) (smooth global trends!)
    """
    X_tr = X_all[tr_idx]
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.where(X_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr.std(axis=0, keepdims=True))
    Xs = np.clip((X_all - mu) / sd, -4.5, 4.5).astype(np.float32)

    qs = np.linspace(0.0, 1.0, n_bins + 1)
    ple_chunks = []
    for j in range(X_all.shape[1]):
        edges = np.unique(np.quantile(X_tr[:, j], qs))
        if len(edges) <= 1:
            continue
        col = X_all[:, j]
        if len(edges) == 2:
            denom = max(float(edges[1] - edges[0]), 1e-6)
            ple_chunks.append(np.clip((col - edges[0]) / denom, 0.0, 1.0)[:, None])
        else:
            lo = edges[:-1][None, :]
            hi = edges[1:][None, :]
            ple_chunks.append(np.clip((col[:, None] - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0))

    ang = Xs[:, :, None] * np.array([0.5, 1.0], dtype=np.float32)[None, None, :]
    fourier = np.concatenate([Xs, np.sin(ang).reshape(len(Xs), -1), np.cos(ang).reshape(len(Xs), -1)], axis=1)
    if ple_chunks:
        return np.concatenate([np.concatenate(ple_chunks, axis=1), fourier], axis=1).astype(np.float32)
    return fourier.astype(np.float32)


def slice_bank_trimmed(bank, idx_t, phys_rt_gpu=None):
    """Bit-exact slice_bank trimming padded element/process dimensions to the batch's actual max."""
    b = slice_bank(bank, idx_t)
    ne_max = max(1, int(b["comp_mask"].sum(dim=1).max().item()))
    np_max = max(1, int(b["proc_mask"].sum(dim=1).max().item()))
    if ne_max < b["comp_x"].size(1):
        b["comp_x"] = b["comp_x"][:, :ne_max, :]
        b["comp_mask"] = b["comp_mask"][:, :ne_max]
        b["comp_adj"] = b["comp_adj"][:, :ne_max, :ne_max]
        b["comp_edge_attr"] = b["comp_edge_attr"][:, :ne_max, :ne_max, :]
    if np_max < b["proc_x"].size(1):
        b["proc_step_ids"] = b["proc_step_ids"][:, :np_max]
        b["proc_x"] = b["proc_x"][:, :np_max, :]
        b["proc_mask"] = b["proc_mask"][:, :np_max]
        b["proc_adj"] = b["proc_adj"][:, :np_max, :np_max]
        b["proc_edge_attr"] = b["proc_edge_attr"][:, :np_max, :np_max, :]
        if "th_step_phys" in b:
            b["th_step_phys"] = b["th_step_phys"][:, :np_max, :]
    if phys_rt_gpu is not None:
        b["phys_rt"] = phys_rt_gpu[idx_t]
    return b


@torch.no_grad()
def get_thermo_augmented_bank(graphs, meta, thermo_ckpt, device="cuda:0", use_thermo=True):
    """Build GPU-resident tensor bank and attach frozen Stage-1 ThermoNet_v6 explicit physics ONCE per checkpoint."""
    base_bank = get_tensor_bank(graphs, device=device)
    if not use_thermo:
        return base_bank
    ck_key = (id(graphs), str(thermo_ckpt), str(device))
    if ck_key in _THERMO_BANK_CACHE:
        return _THERMO_BANK_CACHE[ck_key]

    if thermo_ckpt is None:
        seed_everything(0)
    tn = ThermoNet_v6(
        comp_node_dim=meta["comp_node_dim"],
        comp_edge_dim=meta["comp_edge_dim"],
        global_comp_dim=meta["global_comp_dim"],
        d_model=224, n_comp_layers=4, n_thermo_layers=2, n_heads=8, dropout=0.0,
    ).to(device)
    if thermo_ckpt is not None:
        ck = torch.load(thermo_ckpt, map_location="cpu", weights_only=False)
        tn.load_state_dict(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck, strict=True)
    tn.eval()

    N = base_bank["comp_x"].size(0)
    L = base_bank["proc_x"].size(1)
    th_crit = torch.zeros((N, 5), dtype=torch.float32, device=device)
    th_crit_norm = torch.zeros((N, 5), dtype=torch.float32, device=device)
    th_step_phys = torch.zeros((N, L, 20), dtype=torch.float32, device=device)
    th_ppt_loss = torch.zeros((N,), dtype=torch.float32, device=device)
    th_summary = torch.zeros((N, 53), dtype=torch.float32, device=device)

    for s in range(0, N, 512):
        e = min(N, s + 512)
        idx_t = torch.arange(s, e, device=device)
        b = slice_bank(base_bank, idx_t)
        px, gc, tctx, pmask, plen = b["proc_x"], b["global_comp"], b["test_ctx"], b["proc_mask"], b["proc_len"]
        h_el, z_c, _ = tn.encode_chemistry(b["comp_x"], b["comp_edge_attr"], b["comp_mask"], gc, el_drop_p=0.0)
        T_m_K = (gc[:, 8] * 3000.0).clamp(600.0, 3800.0)
        # V11 P0-3 fix: NEVER query missing-T steps (e.g. MELT_CAST/HOT_WORK/QUENCH_COOL w/o T)
        # out-of-domain at 298.15 K! Clamp valid equilibrium queries to >=350 K and zero-mask missing-T steps.
        has_T = (px[:, :, 1] > 0.5).float()
        step_T_raw = (px[:, :, 0] * 1000.0 + 273.15).clamp(77.0, 2600.0)
        step_T_K = has_T * step_T_raw.clamp(350.0, 2600.0) + (1.0 - has_T) * 350.0
        test_T_K = (tctx[:, 0] * 1000.0 + 273.15).clamp(350.0, 2200.0).unsqueeze(1)
        rt_T_K = torch.full((e - s, 1), 350.0, device=device, dtype=px.dtype)

        all_T_K = torch.cat([step_T_K, test_T_K, rt_T_K], dim=1)
        _, pf_all, gm_all, _ = tn.query_temperatures(h_el, z_c, b["comp_mask"], all_T_K, T_m_K)
        crit = tn.predict_critical(z_c)
        t_sol, t_liq, t_solvus, t_mat, f_ppt_max = crit.unbind(dim=-1)

        has_T_u = has_T.unsqueeze(-1)
        pf_steps = pf_all[:, :L, :] * has_T_u
        gm_steps = (gm_all[:, :L] / 100.0).clamp(-3.0, 3.0).unsqueeze(-1) * has_T_u
        pf_prev = torch.cat([pf_steps[:, :1, :], pf_steps[:, :-1, :]], dim=1)
        has_T_prev = torch.cat([has_T_u[:, :1, :], has_T_u[:, :-1, :]], dim=1)
        df_steps = (pf_steps - pf_prev) * (has_T_u * has_T_prev)

        tm_u = T_m_K.unsqueeze(1)
        dT_sv = (((step_T_K - t_solvus.unsqueeze(1)) / tm_u).clamp(-1.5, 1.5).unsqueeze(-1)) * has_T_u
        dT_so = (((t_sol.unsqueeze(1) - step_T_K) / tm_u).clamp(-1.0, 1.5).unsqueeze(-1)) * has_T_u
        dT_mt = (((step_T_K - t_mat.unsqueeze(1)) / tm_u).clamp(-1.5, 1.5).unsqueeze(-1)) * has_T_u
        step_phys = torch.cat([pf_steps, df_steps, dT_sv, dT_so, dT_mt, gm_steps], dim=-1)

        f_ppt_test = pf_all[:, L, 4:8].sum(dim=-1)
        f_ppt_rt = pf_all[:, L + 1, 4:8].sum(dim=-1)
        ppt_loss = (f_ppt_rt - f_ppt_test).clamp(min=0.0, max=0.8)
        crit_norm = torch.stack([t_sol / 2000.0, (t_liq - t_sol) / 400.0, t_solvus / 2000.0, t_mat / 2000.0, f_ppt_max], dim=-1)

        pm_T = (pmask.float() * has_T).unsqueeze(-1)
        has_any_T = (pm_T.sum(dim=1) > 0.5).float()
        th_mean = (step_phys * pm_T).sum(dim=1) / pm_T.sum(dim=1).clamp(min=1.0)
        step_pos = torch.arange(L, device=device).unsqueeze(0).expand(e - s, L)
        valid_pos = torch.where((pmask & (has_T > 0.5)), step_pos, torch.full_like(step_pos, -1))
        last_t_i = valid_pos.max(dim=1).values.clamp(min=0).view(-1, 1, 1).expand(-1, 1, 20)
        th_last = step_phys.gather(1, last_t_i).squeeze(1) * has_any_T
        th_max_pf = (step_phys[:, :, :8] * pm_T).max(dim=1).values * has_any_T

        th_crit[s:e] = crit
        th_crit_norm[s:e] = crit_norm
        th_step_phys[s:e] = step_phys
        th_ppt_loss[s:e] = ppt_loss
        th_summary[s:e] = torch.cat([torch.tanh(crit_norm), th_mean, th_last, th_max_pf], dim=-1)

    aug_bank = dict(base_bank)
    aug_bank.update({
        "th_crit": th_crit, "th_crit_norm": th_crit_norm,
        "th_step_phys": th_step_phys, "th_ppt_loss": th_ppt_loss, "th_summary": th_summary,
    })
    _THERMO_BANK_CACHE[ck_key] = aug_bank
    return aug_bank


def compute_alloy_loss_v6(
    out,
    batch,
    w_micro: float = 0.28,
    w_pair: float = 0.65,
    w_hv: float = 0.18,
    w_moe_bal: float = 0.015,
    scale_ys: float = 350.0,
    scale_uts: float = 400.0,
    scale_el: float = 12.0,
    hp_prior_w: float = 0.04,
):
    """Independent K-head Rank-1 BatchEnsemble loss + pairwise contrast + microstructure supervision (ZERO c_hp/tau_c anchors!)."""
    K = out["ys_k"].size(1)

    def reg_k_term(pred_k, target, lv_k, scale, wt):
        fin = torch.isfinite(target)
        m = fin.float().unsqueeze(1)
        den = (m.sum() * K).clamp(min=1.0)
        y_safe = torch.where(fin.unsqueeze(1), target.unsqueeze(1), pred_k.detach())
        err = (pred_k - y_safe) / scale
        pt = (0.75 * (err ** 2) + 0.25 * F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none", beta=0.45)) * m
        loss_p = pt.sum() / den
        if lv_k is not None:
            nv = 0.5 * (torch.exp(-lv_k) * (err.detach() ** 2) + lv_k) * m
            return wt * (loss_p + 0.10 * (nv.sum() / den))
        return wt * loss_p

    loss = (
        reg_k_term(out["ys_k"], batch["y_ys"], out["lv_k"][:, :, 0], scale_ys, 1.35)
        + reg_k_term(out["uts_k"], batch["y_uts"], out["lv_k"][:, :, 1], scale_uts, 1.00)
        + reg_k_term(out["el_k"], batch["y_el"], out["lv_k"][:, :, 2], scale_el, 0.85)
    )

    if w_hv > 0:
        fin_hv = torch.isfinite(batch["y_hv"])
        m_hv = fin_hv.float()
        y_hvs = torch.where(fin_hv, batch["y_hv"], out["hv"].detach())
        eh = (out["hv"] - y_hvs) / 250.0
        loss = loss + w_hv * ((0.7 * eh ** 2 + 0.3 * F.smooth_l1_loss(eh, torch.zeros_like(eh), reduction="none", beta=0.4)) * m_hv).sum() / m_hv.sum().clamp(min=1.0)

    if w_micro > 0:
        m_ph = batch["y_phase"] >= 0
        p_safe = torch.where(m_ph, batch["y_phase"], torch.zeros_like(batch["y_phase"]))
        ce_ph = F.cross_entropy(out["phase_logits"], p_safe, reduction="none") * m_ph.float()
        loss = loss + w_micro * (ce_ph.sum() / m_ph.float().sum().clamp(min=1.0))

        m_hp = torch.isfinite(batch["y_hp"])
        hp_safe = torch.where(m_hp.unsqueeze(1), batch["y_hp"].unsqueeze(1), out["hp_k"].detach())
        hp_l = F.smooth_l1_loss(out["hp_k"], hp_safe, reduction="none", beta=0.25) * m_hp.float().unsqueeze(1)
        loss = loss + (w_micro * 1.6) * (hp_l.sum() / (m_hp.float().sum() * K).clamp(min=1.0))

        if hp_prior_w > 0:
            un_f = (~m_hp).float().unsqueeze(1)
            loss = loss + hp_prior_w * (((out["hp_k"] + 0.75) ** 2) * un_f).sum() / (un_f.sum() * K).clamp(min=1.0)

    if w_pair > 0:
        aid = batch["alloy_ids"]
        pid = batch["proc_ids"]
        pm_f = torch.triu((aid.unsqueeze(1) == aid.unsqueeze(0)) & (pid.unsqueeze(1) != pid.unsqueeze(0)), diagonal=1).float()
        for pk, yk, sc, pw in [("ys", "y_ys", scale_ys, 1.0), ("uts", "y_uts", scale_uts, 0.75), ("el", "y_el", scale_el, 0.65)]:
            true_t = batch[yk]
            pred_t = out[pk]
            fin = torch.isfinite(true_t)
            vm = pm_f * (fin.unsqueeze(1) & fin.unsqueeze(0)).float()
            ys_s = torch.where(fin, true_t, pred_t.detach())
            dp = (pred_t.unsqueeze(1) - pred_t.unsqueeze(0)) / sc
            dt = (ys_s.unsqueeze(1) - ys_s.unsqueeze(0)) / sc
            loss = loss + (w_pair * pw) * (F.smooth_l1_loss(dp, dt, reduction="none", beta=0.25) * vm).sum() / vm.sum().clamp(min=1.0)

    if w_moe_bal > 0 and "moe_gate" in out and out["moe_gate"].size(-1) > 1:
        mean_g = out["moe_gate"].mean(dim=0)
        Km = mean_g.size(0)
        loss = loss + w_moe_bal * Km * ((mean_g - 1.0 / Km) ** 2).sum()

    return loss


@torch.no_grad()
def predict_v6(model, graphs, indices, device="cuda:0", batch_size=512, return_latent=False, conformal_scales=None, bank=None, phys_rt_gpu=None):
    _ensure_cudnn_ok(device)
    model.eval()
    if bank is None:
        bank = get_tensor_bank(graphs, device=device)
    N = len(indices)
    out_np = {
        "ys": np.zeros(N), "uts": np.zeros(N), "el": np.zeros(N), "hv": np.zeros(N),
        "hp": np.zeros(N), "k_hp": np.zeros(N), "c_hp": np.zeros(N),
        "psi_hot": np.zeros(N), "tau_c": np.zeros(N),
        "ys_std": np.zeros(N), "uts_std": np.zeros(N), "el_std": np.zeros(N),
        "ys_pi90_lo": np.zeros(N), "ys_pi90_hi": np.zeros(N),
        "uts_pi90_lo": np.zeros(N), "uts_pi90_hi": np.zeros(N),
        "el_pi90_lo": np.zeros(N), "el_pi90_hi": np.zeros(N),
        "phase_probs": np.zeros((N, model.n_phase_classes)),
        "moe_gate": np.zeros((N, model.n_experts)),
        "T_solidus_K": np.full(N, np.nan),
        "T_solvus_K": np.full(N, np.nan),
        "f_ppt_max": np.full(N, np.nan),
    }
    lat_list = []
    idx_t = torch.tensor(indices, dtype=torch.long, device=device)
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        b = slice_bank_trimmed(bank, idx_t[s:e], phys_rt_gpu=phys_rt_gpu)
        o = model(b, return_latent=return_latent, aug=False)
        for k in ("ys", "uts", "el", "hv", "hp", "k_hp", "c_hp", "psi_hot", "tau_c"):
            out_np[k][s:e] = o[k].cpu().numpy()
        # Combine K=16 Rank-1 epistemic std + heteroscedastic aleatoric std
        ys_ep = o["ys_k"].var(dim=1).cpu().numpy()
        uts_ep = o["uts_k"].var(dim=1).cpu().numpy()
        el_ep = o["el_k"].var(dim=1).cpu().numpy()
        out_np["ys_std"][s:e] = np.sqrt(ys_ep + np.exp(o["ys_logvar"].cpu().numpy()) * (350.0 ** 2))
        out_np["uts_std"][s:e] = np.sqrt(uts_ep + np.exp(o["uts_logvar"].cpu().numpy()) * (400.0 ** 2))
        out_np["el_std"][s:e] = np.sqrt(el_ep + np.exp(o["el_logvar"].cpu().numpy()) * (12.0 ** 2))
        out_np["phase_probs"][s:e] = F.softmax(o["phase_logits"], dim=-1).cpu().numpy()
        out_np["moe_gate"][s:e] = o["moe_gate"].cpu().numpy()
        if o.get("thermo_crit") is not None:
            cr = o["thermo_crit"].cpu().numpy()
            out_np["T_solidus_K"][s:e] = cr[:, 0]
            out_np["T_solvus_K"][s:e] = cr[:, 2]
            out_np["f_ppt_max"][s:e] = cr[:, 4]
        if return_latent:
            lat_list.append(o["latent"].cpu().numpy())

    q_ys = float(conformal_scales.get("ys", 1.645)) if conformal_scales else 1.645
    q_uts = float(conformal_scales.get("uts", 1.645)) if conformal_scales else 1.645
    q_el = float(conformal_scales.get("el", 1.645)) if conformal_scales else 1.645

    out_np["ys_pi90_lo"] = np.clip(out_np["ys"] - q_ys * out_np["ys_std"], 0.0, None)
    out_np["ys_pi90_hi"] = out_np["ys"] + q_ys * out_np["ys_std"]
    out_np["uts_pi90_lo"] = np.clip(out_np["uts"] - q_uts * out_np["uts_std"], 0.0, None)
    out_np["uts_pi90_hi"] = out_np["uts"] + q_uts * out_np["uts_std"]
    out_np["el_pi90_lo"] = np.clip(out_np["el"] - q_el * out_np["el_std"], 0.0, None)
    out_np["el_pi90_hi"] = out_np["el"] + q_el * out_np["el_std"]
    if return_latent:
        out_np["latent"] = np.concatenate(lat_list, axis=0)
    return out_np


def calibrate_split_conformal(pred_val, graphs, val_idx, alpha=0.10):
    scales = {}
    for pk, yk, sk in [("ys", "y_ys", "ys_std"), ("uts", "y_uts", "uts_std"), ("el", "y_el", "el_std")]:
        yt = np.array([graphs[i][yk] for i in val_idx], dtype=float)
        m = np.isfinite(yt)
        if m.sum() >= 15:
            scores = np.abs(yt[m] - pred_val[pk][m]) / np.clip(pred_val[sk][m], 1.0, None)
            n = len(scores)
            q_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
            scales[pk] = float(np.quantile(scores, q_level))
        else:
            scales[pk] = 1.645
    return scales


def train_alloy_progfm_v6(
    graphs,
    train_idx,
    meta,
    thermo_ckpt: str = None,
    val_idx=None,
    epochs: int = 90,
    batch_size: int = 192,
    lr: float = 2.0e-3,
    wd: float = 5.0e-3,
    seed: int = 42,
    device: str = "cuda:0",
    d_model: int = 256,
    n_experts: int = 6,
    model_kwargs: dict = None,
    loss_kwargs: dict = None,
    verbose: bool = False,
):
    """Train Stage-2 AlloyProGFM_v6 with frozen Stage-1 ThermoNet_v6 + Hybrid PLE-8/Fourier + Confidence-Gated Physics."""
    _ensure_cudnn_ok(device)
    seed_everything(seed)
    X_rt_raw, _ = load_raw_phys_rt_matrix(meta)

    if val_idx is None:
        tr_sub, val_sub = split_train_val_by_group(graphs, train_idx, val_frac=0.12, seed=seed)
    else:
        tr_sub, val_sub = list(train_idx), list(val_idx)

    # Automatic training temperature envelope detection (STRICTLY from tr_sub, ZERO test leakage!)
    t_tr_vals = np.array([float(graphs[i]["test_temp_C"]) for i in tr_sub], dtype=np.float32)
    t_tr_hi = float(np.percentile(t_tr_vals, 99.5))
    t_tr_lo = float(np.percentile(t_tr_vals, 0.5))

    # Strictly leak-free Hybrid PLE-8 + Linear + Fixed-Fourier(0.5, 1.0) fitted ONLY on tr_sub!
    X_enc = fit_transform_hybrid_ple_fourier(X_rt_raw, tr_sub, n_bins=8)
    phys_rt_gpu = torch.tensor(X_enc, dtype=torch.float32, device=device)

    mk = dict(
        comp_node_dim=meta["comp_node_dim"],
        comp_edge_dim=meta["comp_edge_dim"],
        global_comp_dim=meta["global_comp_dim"],
        n_step_types=meta["n_step_types"],
        proc_node_dim=meta["proc_node_dim"],
        proc_edge_dim=meta["proc_edge_dim"],
        test_ctx_dim=meta["test_ctx_dim"],
        n_phase_classes=meta["n_phase_classes"],
        phys_rt_dim=int(X_enc.shape[1]),
        d_model=d_model,
        n_experts=n_experts,
        t_tr_hi=t_tr_hi,
        t_tr_lo=t_tr_lo,
    )
    if model_kwargs:
        mk.update(model_kwargs)
    use_thermo = mk.get("use_thermo_pretrain", True)

    model = AlloyProGFM_v6(**mk).to(device)
    if thermo_ckpt is not None and use_thermo:
        model.load_pretrained_thermo(thermo_ckpt, strict=True)
    for p in model.thermo_net.parameters():
        p.requires_grad_(False)

    bank = get_thermo_augmented_bank(graphs, meta, thermo_ckpt, device=device, use_thermo=use_thermo)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd, fused=("cuda" in str(device)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_t_params = [pe.data for pe, pm in zip(ema_model.parameters(), model.parameters()) if pm.requires_grad]
    mod_t_params = [pm.data for pm in model.parameters() if pm.requires_grad]

    lk = loss_kwargs or {}
    rng = np.random.RandomState(seed)
    best_val, best_state = 1e18, copy.deepcopy(model.state_dict())

    val_y_ys = np.array([graphs[i]["y_ys"] for i in val_sub], dtype=float)
    val_y_uts = np.array([graphs[i]["y_uts"] for i in val_sub], dtype=float)
    val_y_el = np.array([graphs[i]["y_el"] for i in val_sub], dtype=float)

    for ep in range(epochs):
        model.train()
        model.thermo_net.eval()
        batches = build_epoch_batches(graphs, tr_sub, batch_size=batch_size, rng=rng, group_prob=0.50)
        for b_idx in batches:
            idx_t = torch.tensor(b_idx, dtype=torch.long, device=device)
            b = slice_bank_trimmed(bank, idx_t, phys_rt_gpu=phys_rt_gpu)
            opt.zero_grad(set_to_none=True)
            out = model(b, aug=True)
            loss = compute_alloy_loss_v6(out, b, **lk)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 2.5)
            opt.step()

            with torch.no_grad():
                torch._foreach_mul_(ema_t_params, 0.96)
                torch._foreach_add_(ema_t_params, mod_t_params, alpha=0.04)
        sched.step()

        if ep >= 8 and ((ep + 1) % 3 == 0 or ep >= epochs - 6):
            ev_m = ema_model if ep >= 15 else model
            pv = predict_v6(ev_m, graphs, val_sub, device=device, bank=bank, phys_rt_gpu=phys_rt_gpu)
            sc, cnt = 0.0, 0
            for pk, yt, div in [("ys", val_y_ys, 350.0), ("uts", val_y_uts, 400.0), ("el", val_y_el, 12.0)]:
                m = np.isfinite(yt)
                if m.sum() >= 3:
                    sc += float(np.sqrt(np.mean(((pv[pk][m] - yt[m]) / div) ** 2)))
                    cnt += 1
            sc = sc / max(cnt, 1)
            if sc < best_val:
                best_val = sc
                best_state = copy.deepcopy(ev_m.state_dict())
            if verbose and ((ep + 1) % 30 == 0 or ep == epochs - 1):
                ys_r = float(np.sqrt(np.mean((pv["ys"][np.isfinite(val_y_ys)] - val_y_ys[np.isfinite(val_y_ys)]) ** 2)))
                print(f"    ep {ep+1:3d}/{epochs} | val_YS_RMSE={ys_r:.1f} | score={sc:.4f} (best={best_val:.4f})", flush=True)

    model.load_state_dict(best_state)
    pv_best = predict_v6(model, graphs, val_sub, device=device, bank=bank, phys_rt_gpu=phys_rt_gpu)
    conf_scales = calibrate_split_conformal(pv_best, graphs, val_sub, alpha=0.10)
    return model, conf_scales, bank, phys_rt_gpu


def train_predict_ensemble_v6(
    graphs,
    train_idx,
    test_idx,
    meta,
    thermo_ckpt: str = None,
    seeds=(42, 43, 44),
    epochs: int = 90,
    device: str = "cuda:0",
    model_kwargs: dict = None,
    loss_kwargs: dict = None,
    return_latent: bool = False,
):
    preds = []
    for s in seeds:
        m, cscales, bank, phys_rt_gpu = train_alloy_progfm_v6(
            graphs, train_idx, meta, thermo_ckpt=thermo_ckpt,
            epochs=epochs, seed=s, device=device,
            model_kwargs=model_kwargs, loss_kwargs=loss_kwargs,
        )
        preds.append(predict_v6(
            m, graphs, test_idx, device=device, return_latent=return_latent,
            conformal_scales=cscales, bank=bank, phys_rt_gpu=phys_rt_gpu,
        ))

    agg = {}
    for k in (
        "ys", "uts", "el", "hv", "hp", "k_hp", "c_hp", "psi_hot", "tau_c",
        "ys_pi90_lo", "ys_pi90_hi", "uts_pi90_lo", "uts_pi90_hi", "el_pi90_lo", "el_pi90_hi",
        "phase_probs", "moe_gate", "T_solidus_K", "T_solvus_K", "f_ppt_max",
    ):
        agg[k] = np.mean([p[k] for p in preds], axis=0)
    for k, sk in [("ys", "ys_std"), ("uts", "uts_std"), ("el", "el_std")]:
        epist = np.var([p[k] for p in preds], axis=0)
        aleat = np.mean([p[sk] ** 2 for p in preds], axis=0)
        agg[sk] = np.sqrt(epist + aleat)
    if return_latent:
        agg["latent"] = np.mean([p["latent"] for p in preds], axis=0)
    return agg
