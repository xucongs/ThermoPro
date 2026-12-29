#!/usr/bin/env python3
"""Tensor bank collation, grouped train/validation splitting, and batching utilities."""


import copy
import math
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from thermopro.graph_layers import AlloyProGFM, TabularResNet


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_BANK_CACHE = {}


def build_dense_tensor_bank(graphs, device="cuda"):
    N = len(graphs)
    max_e = max(int(g["comp_x"].size(0)) for g in graphs)
    max_p = max(int(g["proc_x"].size(0)) for g in graphs)
    de = int(graphs[0]["comp_x"].size(1))
    dee = int(graphs[0]["comp_edge_attr"].size(1))
    dg = int(graphs[0]["global_comp"].size(0))
    dp = int(graphs[0]["proc_x"].size(1))
    dpe = int(graphs[0]["proc_edge_attr"].size(1))
    dc = int(graphs[0]["test_ctx"].size(0))

    comp_x = torch.zeros((N, max_e, de), dtype=torch.float32)
    comp_mask = torch.zeros((N, max_e), dtype=torch.bool)
    comp_adj = torch.zeros((N, max_e, max_e), dtype=torch.bool)
    comp_ea = torch.zeros((N, max_e, max_e, dee), dtype=torch.float32)
    global_comp = torch.zeros((N, dg), dtype=torch.float32)

    proc_sids = torch.zeros((N, max_p), dtype=torch.long)
    proc_x = torch.zeros((N, max_p, dp), dtype=torch.float32)
    proc_mask = torch.zeros((N, max_p), dtype=torch.bool)
    proc_adj = torch.zeros((N, max_p, max_p), dtype=torch.bool)
    proc_ea = torch.zeros((N, max_p, max_p, dpe), dtype=torch.float32)
    proc_len = torch.zeros((N,), dtype=torch.long)

    test_ctx = torch.zeros((N, dc), dtype=torch.float32)
    y_ys = torch.full((N,), float("nan"), dtype=torch.float32)
    y_uts = torch.full((N,), float("nan"), dtype=torch.float32)
    y_el = torch.full((N,), float("nan"), dtype=torch.float32)
    y_hv = torch.full((N,), float("nan"), dtype=torch.float32)
    y_hp = torch.full((N,), float("nan"), dtype=torch.float32)
    y_phase = torch.full((N,), -1, dtype=torch.long)

    alloy_keys = [(g["canonical_formula"], round(float(g["test_temp_C"]), 1), g["test_mode"]) for g in graphs]
    proc_sigs = [g["process_sig"] for g in graphs]
    ak_map = {k: i for i, k in enumerate(sorted(set(alloy_keys)))}
    ps_map = {k: i for i, k in enumerate(sorted(set(proc_sigs)))}
    alloy_ids = torch.tensor([ak_map[k] for k in alloy_keys], dtype=torch.long)
    proc_ids = torch.tensor([ps_map[k] for k in proc_sigs], dtype=torch.long)

    for i, g in enumerate(graphs):
        ne = g["comp_x"].size(0)
        comp_x[i, :ne] = g["comp_x"]
        comp_mask[i, :ne] = True
        ei = g["comp_edge_index"]
        ea = g["comp_edge_attr"]
        comp_adj[i, ei[1], ei[0]] = True
        comp_ea[i, ei[1], ei[0]] = ea
        global_comp[i] = g["global_comp"]

        np_n = g["proc_x"].size(0)
        proc_sids[i, :np_n] = g["proc_step_ids"]
        proc_x[i, :np_n] = g["proc_x"]
        proc_mask[i, :np_n] = True
        proc_len[i] = np_n
        pei = g["proc_edge_index"]
        pea = g["proc_edge_attr"]
        proc_adj[i, pei[1], pei[0]] = True
        proc_ea[i, pei[1], pei[0]] = pea

        test_ctx[i] = g["test_ctx"]
        y_ys[i] = float(g["y_ys"])
        y_uts[i] = float(g["y_uts"])
        y_el[i] = float(g["y_el"])
        y_hv[i] = float(g["y_hv"])
        y_hp[i] = float(g["y_hp"])
        y_phase[i] = int(g["y_phase"])

    return {
        "comp_x": comp_x.to(device),
        "comp_mask": comp_mask.to(device),
        "comp_adj": comp_adj.to(device),
        "comp_edge_attr": comp_ea.to(device),
        "global_comp": global_comp.to(device),
        "proc_step_ids": proc_sids.to(device),
        "proc_x": proc_x.to(device),
        "proc_mask": proc_mask.to(device),
        "proc_adj": proc_adj.to(device),
        "proc_edge_attr": proc_ea.to(device),
        "proc_len": proc_len.to(device),
        "test_ctx": test_ctx.to(device),
        "y_ys": y_ys.to(device),
        "y_uts": y_uts.to(device),
        "y_el": y_el.to(device),
        "y_hv": y_hv.to(device),
        "y_hp": y_hp.to(device),
        "y_phase": y_phase.to(device),
        "alloy_ids": alloy_ids.to(device),
        "proc_ids": proc_ids.to(device),
    }


def get_tensor_bank(graphs, device="cuda"):
    key = (id(graphs), len(graphs), str(device))
    if key not in _BANK_CACHE:
        _BANK_CACHE[key] = build_dense_tensor_bank(graphs, device=device)
    return _BANK_CACHE[key]


def slice_bank(bank, idx_tensor):
    return {k: v[idx_tensor] for k, v in bank.items()}


def collate_dual_graphs(graph_list, device="cpu"):
    return build_dense_tensor_bank(graph_list, device=device)


def build_epoch_batches(graphs, indices, batch_size: int = 128, rng=None, group_prob: float = 0.6):
    if rng is None:
        rng = np.random.RandomState()
    by_alloy = defaultdict(list)
    for idx in indices:
        g = graphs[idx]
        key = (g["canonical_formula"], round(float(g["test_temp_C"]), 1), g["test_mode"])
        by_alloy[key].append(idx)

    blocks = []
    for key, lst in by_alloy.items():
        lst_copy = list(lst)
        rng.shuffle(lst_copy)
        if len(lst_copy) >= 2 and rng.rand() < group_prob:
            for i in range(0, len(lst_copy), 8):
                blocks.append(lst_copy[i : i + 8])
        else:
            for item in lst_copy:
                blocks.append([item])
    rng.shuffle(blocks)

    ordered = [idx for blk in blocks for idx in blk]
    return [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]


# ---------------------------------------------------------------------------
# Zero-CPU-Sync Physics-Informed Multi-Task + Pairwise + Masked SSL Loss
# ---------------------------------------------------------------------------
def compute_alloy_loss(
    out,
    batch,
    w_ys: float = 1.2,
    w_uts: float = 1.0,
    w_el: float = 1.1,
    w_hv: float = 0.25,
    w_micro: float = 0.25,
    w_pair: float = 0.65,
    w_nll: float = 0.12,
    w_ssl: float = 0.12,
    scale_ys: float = 300.0,
    scale_uts: float = 300.0,
    scale_el: float = 10.0,
    scale_hv: float = 200.0,
):
    def reg_term(pred, target, logvar, scale, weight):
        fin = torch.isfinite(target)
        m = fin.float()
        y_safe = torch.where(fin, target, pred.detach())
        e = (pred - y_safe) / scale
        den = m.sum().clamp(min=1.0)
        # Hybrid MSE + Huber focuses tightly on RMSE while remaining outlier-resilient
        pt = (0.65 * (e ** 2) + 0.35 * F.smooth_l1_loss(e, torch.zeros_like(e), reduction="none", beta=0.4)) * m
        loss_p = pt.sum() / den
        if logvar is not None and w_nll > 0:
            # Detached residual variance NLL: ZERO variance-inflation interference on mean prediction!
            nv = 0.5 * (torch.exp(-logvar) * (e.detach() ** 2) + logvar) * m
            return weight * (loss_p + w_nll * (nv.sum() / den))
        return weight * loss_p

    total = (
        reg_term(out["ys"], batch["y_ys"], out["ys_logvar"], scale_ys, w_ys)
        + reg_term(out["uts"], batch["y_uts"], out["uts_logvar"], scale_uts, w_uts)
        + reg_term(out["el"], batch["y_el"], out["el_logvar"], scale_el, w_el)
        + reg_term(out["hv"], batch["y_hv"], None, scale_hv, w_hv)
    )

    if w_micro > 0:
        pm = batch["y_phase"] >= 0
        p_safe = torch.where(pm, batch["y_phase"], torch.zeros_like(batch["y_phase"]))
        ce_vec = F.cross_entropy(out["phase_logits"], p_safe, reduction="none") * pm.float()
        total = total + w_micro * (ce_vec.sum() / pm.float().sum().clamp(min=1.0))

        hm = torch.isfinite(batch["y_hp"])
        hp_safe = torch.where(hm, batch["y_hp"], out["hp"].detach())
        hp_vec = F.smooth_l1_loss(out["hp"], hp_safe, reduction="none", beta=0.3) * hm.float()
        total = total + w_micro * (hp_vec.sum() / hm.float().sum().clamp(min=1.0))

    if w_pair > 0:
        aid = batch["alloy_ids"]
        pid = batch["proc_ids"]
        pm_f = torch.triu((aid.unsqueeze(1) == aid.unsqueeze(0)) & (pid.unsqueeze(1) != pid.unsqueeze(0)), diagonal=1).float()
        for pred_t, true_t, sc in [(out["ys"], batch["y_ys"], scale_ys), (out["uts"], batch["y_uts"], scale_uts), (out["el"], batch["y_el"], scale_el)]:
            fin = torch.isfinite(true_t)
            vm = pm_f * (fin.unsqueeze(1) & fin.unsqueeze(0)).float()
            ys_s = torch.where(fin, true_t, pred_t.detach())
            dp = (pred_t.unsqueeze(1) - pred_t.unsqueeze(0)) / sc
            dt = (ys_s.unsqueeze(1) - ys_s.unsqueeze(0)) / sc
            total = total + w_pair * (F.smooth_l1_loss(dp, dt, reduction="none", beta=0.25) * vm).sum() / vm.sum().clamp(min=1.0)

    if w_ssl > 0 and out.get("ssl_mask") is not None:
        sm = out["ssl_mask"].float()  # [B, P]
        s_den = sm.sum().clamp(min=1.0)
        B, P, C = out["ssl_logits"].shape
        ce_ssl = F.cross_entropy(out["ssl_logits"].reshape(B * P, C), batch["proc_step_ids"].reshape(B * P), reduction="none").reshape(B, P)
        total = total + w_ssl * (ce_ssl * sm).sum() / s_den
        tk = sm * (batch["proc_x"][:, :, 1] > 0.5).float()
        ht_err = F.smooth_l1_loss(out["ssl_homT"], batch["proc_x"][:, :, 2], reduction="none", beta=0.2) * tk
        total = total + w_ssl * ht_err.sum() / tk.sum().clamp(min=1.0)

    return total


def split_train_val_by_group(graphs, train_indices, val_frac: float = 0.15, seed: int = 42):
    by_grp = defaultdict(list)
    for i in train_indices:
        by_grp[graphs[i]["comp_group_key"]].append(i)
    grps = sorted(by_grp.keys())
    if len(grps) < 5:
        return list(train_indices), []
    rng = np.random.RandomState(seed)
    rng.shuffle(grps)
    n_val = max(1, int(round(val_frac * len(grps))))
    tr = [i for g in grps[n_val:] for i in by_grp[g]]
    va = [i for g in grps[:n_val] for i in by_grp[g]]
    return tr, va


@torch.no_grad()
def predict_model(model, graphs, indices, device="cuda", batch_size: int = 256, return_latent: bool = False):
    model.eval()
    use_bank = (len(graphs) > 1000) or (len(indices) < len(graphs))
    bank = get_tensor_bank(graphs, device=device) if use_bank else build_dense_tensor_bank(graphs, device=device)

    ys_l, uts_l, el_l, hv_l, hp_l = [], [], [], [], []
    ys_std_l, uts_std_l, el_std_l = [], [], []
    phase_probs_l, latents_l = [], []

    for i in range(0, len(indices), batch_size):
        idx_t = torch.tensor(indices[i : i + batch_size], dtype=torch.long, device=device)
        b = slice_bank(bank, idx_t)
        out = model(b, return_latent=return_latent, return_attn=False, mask_proc_steps=False, aug=False)
        ys_l.append(out["ys"].cpu().numpy())
        uts_l.append(out["uts"].cpu().numpy())
        el_l.append(out["el"].cpu().numpy())
        hv_l.append(out["hv"].cpu().numpy())
        hp_l.append(out["hp"].cpu().numpy())
        ys_std_l.append((torch.exp(0.5 * out["ys_logvar"]) * 300.0).cpu().numpy())
        uts_std_l.append((torch.exp(0.5 * out["uts_logvar"]) * 300.0).cpu().numpy())
        el_std_l.append((torch.exp(0.5 * out["el_logvar"]) * 10.0).cpu().numpy())
        phase_probs_l.append(F.softmax(out["phase_logits"], dim=-1).cpu().numpy())
        if return_latent:
            latents_l.append(out["latent"].cpu().numpy())

    res = {
        "ys": np.concatenate(ys_l) if ys_l else np.array([]),
        "uts": np.concatenate(uts_l) if uts_l else np.array([]),
        "el": np.concatenate(el_l) if el_l else np.array([]),
        "hv": np.concatenate(hv_l) if hv_l else np.array([]),
        "hp": np.concatenate(hp_l) if hp_l else np.array([]),
        "ys_aleatoric_std": np.concatenate(ys_std_l) if ys_std_l else np.array([]),
        "uts_aleatoric_std": np.concatenate(uts_std_l) if uts_std_l else np.array([]),
        "el_aleatoric_std": np.concatenate(el_std_l) if el_std_l else np.array([]),
        "phase_probs": np.concatenate(phase_probs_l, axis=0) if phase_probs_l else np.empty((0, 5)),
    }
    if return_latent:
        res["latent"] = np.concatenate(latents_l, axis=0) if latents_l else np.empty((0, model.state_dim))
    return res


def combined_val_score(graphs, val_idx, preds):
    scores = []
    for k, pred_k, sc in [("y_ys", "ys", 300.0), ("y_uts", "uts", 300.0), ("y_el", "el", 10.0)]:
        yt = np.array([graphs[i][k] for i in val_idx], dtype=np.float64)
        yp = preds[pred_k]
        m = np.isfinite(yt) & np.isfinite(yp)
        if m.sum() >= 3:
            scores.append(math.sqrt(float(np.mean(((yp[m] - yt[m]) / sc) ** 2))))
    return float(np.mean(scores)) if scores else 1e9


# ---------------------------------------------------------------------------
# Stage-1 / Scratch Trainer (EMA + Physical Jitter + Zero-Sync Loss)
# ---------------------------------------------------------------------------
def train_alloy_gfm(
    graphs,
    train_indices,
    model_kwargs: dict = None,
    epochs: int = 135,
    batch_size: int = 128,
    lr: float = 2.2e-3,
    weight_decay: float = 2.0e-3,
    w_pair: float = 0.65,
    w_ssl: float = 0.12,
    w_micro: float = 0.25,
    seed: int = 42,
    device: str = "cuda",
    patience: int = 30,
    use_val_split: bool = True,
):
    seed_everything(seed)
    bank = get_tensor_bank(graphs, device=device)
    mk = dict(model_kwargs or {})
    mk.setdefault("hidden_dim", 80)
    mk.setdefault("dropout", 0.18)
    model = AlloyProGFM(**mk).to(device)
    ema = copy.deepcopy(model)
    if hasattr(ema, "proc_encoder") and hasattr(ema.proc_encoder, "causal_gru"):
        ema.proc_encoder.causal_gru.flatten_parameters()

    if use_val_split and len(train_indices) >= 40:
        tr_idx, val_idx = split_train_val_by_group(graphs, train_indices, val_frac=0.15, seed=seed)
    else:
        tr_idx, val_idx = list(train_indices), []

    bs = 128 if len(tr_idx) >= 256 else min(64, max(8, len(tr_idx)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 10), eta_min=lr * 0.01)

    best_state = copy.deepcopy(ema.state_dict())
    best_val = 1e9
    no_improve = 0
    rng = np.random.RandomState(seed)
    val_every = 5
    b_va = slice_bank(bank, torch.tensor(val_idx, dtype=torch.long, device=device)) if val_idx else None

    for ep in range(epochs):
        model.train()
        batches = build_epoch_batches(graphs, tr_idx, batch_size=bs, rng=rng, group_prob=0.60)
        for b_idxs in batches:
            idx_t = torch.tensor(b_idxs, dtype=torch.long, device=device)
            b = slice_bank(bank, idx_t)
            opt.zero_grad(set_to_none=True)
            out = model(b, mask_proc_steps=(w_ssl > 0 and not model.comp_only), aug=True)
            loss = compute_alloy_loss(
                out, b,
                w_micro=(w_micro if model.use_micro_mediation else 0.0),
                w_pair=w_pair,
                w_ssl=(w_ssl if not model.comp_only else 0.0),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.98).add_(pm, alpha=0.02)
        sched.step()

        if val_idx and (ep >= 25) and ((ep + 1) % val_every == 0 or ep == epochs - 1):
            ema.eval()
            with torch.no_grad():
                vo = ema(b_va, aug=False)
                sc_list = []
                for pk, yk, sc in [("ys", "y_ys", 300.0), ("uts", "y_uts", 300.0), ("el", "y_el", 10.0)]:
                    yt = b_va[yk]
                    fm = torch.isfinite(yt)
                    if fm.sum() >= 3:
                        sc_list.append(torch.sqrt(((vo[pk][fm] - yt[fm]) / sc).pow(2).mean()).item())
                vscore = float(np.mean(sc_list)) if sc_list else 1e9
            if vscore < best_val - 1e-4:
                best_val = vscore
                best_state = copy.deepcopy(ema.state_dict())
                no_improve = 0
            else:
                no_improve += val_every
                if no_improve >= patience:
                    break

    if val_idx:
        ema.load_state_dict(best_state)
    return ema


# ---------------------------------------------------------------------------
# Stage-2 Cross-Alloy Transfer (Steel Pretrained -> HEA)
# ---------------------------------------------------------------------------
def adapt_pretrained_gfm(
    pretrained_state: dict,
    model_kwargs: dict,
    graphs,
    support_indices: list,
    mode: str = "graph_prompt",
    seed: int = 42,
    device: str = "cuda",
):
    seed_everything(seed)
    bank = get_tensor_bank(graphs, device=device)
    model = AlloyProGFM(**dict(model_kwargs)).to(device)
    model.load_state_dict(pretrained_state, strict=True)

    if mode == "zeroshot" or len(support_indices) == 0:
        return model

    n_sup = len(support_indices)

    if mode == "linear_probe":
        for p in model.parameters():
            p.requires_grad = False
        for m in [model.head_ys, model.head_dsigma, model.head_el, model.head_hv, model.phase_head, model.hp_head, model.res2]:
            for p in m.parameters():
                p.requires_grad = True
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-3, weight_decay=1e-3)
        epochs = 75 if n_sup <= 50 else 100
        l2sp_ref = None

    elif mode == "graph_prompt":
        for p in model.parameters():
            p.requires_grad = False
        model.enable_graph_prompt(n_prompts=4)
        trainable_modules = [
            model.ctx_proj, model.res2, model.phase_head, model.hp_head, model.micro_to_mech,
            model.head_ys, model.head_dsigma, model.head_el, model.head_hv,
            model.domain_adapter,
        ]
        for m in trainable_modules:
            for p in m.parameters():
                p.requires_grad = True
        model.micro_gate.requires_grad = True
        for p in [model.prompt_el, model.prompt_proc, model.film_gamma, model.film_beta]:
            p.requires_grad = True
        if n_sup >= 25 and hasattr(model, "cross_attn"):
            for p in model.cross_attn.parameters():
                p.requires_grad = True
        if n_sup >= 150:
            # On full HEA 5-fold (n~900), gently adapt state_in & res1 with low LR too
            for m in [model.state_in, model.res1]:
                for p in m.parameters():
                    p.requires_grad = True
        opt = torch.optim.AdamW([
            {"params": [model.prompt_el, model.prompt_proc, model.film_gamma, model.film_beta], "lr": 3.5e-3, "weight_decay": 3e-4},
            {"params": [p for m in trainable_modules for p in m.parameters()], "lr": 2.0e-3, "weight_decay": 1.2e-3},
            {"params": [model.micro_gate]
             + (list(model.cross_attn.parameters()) if (n_sup >= 25 and hasattr(model, "cross_attn")) else [])
             + (list(model.state_in.parameters()) + list(model.res1.parameters()) if n_sup >= 150 else []),
             "lr": 6.0e-4, "weight_decay": 1.2e-3},
        ])
        epochs = 75 if n_sup <= 20 else (100 if n_sup <= 100 else 130)
        l2sp_ref = {k: v.detach().clone() for k, v in model.state_dict().items() if k in pretrained_state}

    elif mode == "full_ft":
        backbone_params, head_params = [], []
        head_prefixes = ("res2", "head_", "phase_head", "hp_head", "micro_", "ctx_proj")
        for name, p in model.named_parameters():
            if name.startswith(head_prefixes):
                head_params.append(p)
            else:
                backbone_params.append(p)
        opt = torch.optim.AdamW([
            {"params": backbone_params, "lr": 4.0e-4, "weight_decay": 1.5e-3},
            {"params": head_params, "lr": 2.0e-3, "weight_decay": 1.5e-3},
        ])
        epochs = 70 if n_sup <= 20 else (95 if n_sup <= 100 else 130)
        l2sp_ref = {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        raise ValueError(f"Unknown adapt mode: {mode}")

    if n_sup >= 45:
        tr_idx, val_idx = split_train_val_by_group(graphs, support_indices, val_frac=0.15, seed=seed)
    else:
        tr_idx, val_idx = list(support_indices), []

    bs = min(96, max(8, len(tr_idx)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 10), eta_min=2e-5)
    ema = copy.deepcopy(model)
    if hasattr(ema, "proc_encoder") and hasattr(ema.proc_encoder, "causal_gru"):
        ema.proc_encoder.causal_gru.flatten_parameters()
    best_state = copy.deepcopy(ema.state_dict())
    best_val = 1e9
    no_imp = 0
    rng = np.random.RandomState(seed)
    l2sp_alpha = 6e-3 if n_sup <= 20 else 1.5e-3
    val_every = 5
    b_va = slice_bank(bank, torch.tensor(val_idx, dtype=torch.long, device=device)) if val_idx else None

    for ep in range(epochs):
        model.train()
        batches = build_epoch_batches(graphs, tr_idx, batch_size=bs, rng=rng, group_prob=0.55)
        for b_idxs in batches:
            idx_t = torch.tensor(b_idxs, dtype=torch.long, device=device)
            b = slice_bank(bank, idx_t)
            opt.zero_grad(set_to_none=True)
            out = model(b, mask_proc_steps=False, aug=(n_sup >= 30))
            loss = compute_alloy_loss(
                out, b,
                w_micro=(0.30 if model.use_micro_mediation else 0.0),
                w_pair=0.50,
                w_ssl=0.0,
                w_hv=0.35,
            )
            if l2sp_ref is not None:
                reg = out["ys"].sum() * 0.0
                for name, p in model.named_parameters():
                    if p.requires_grad and name in l2sp_ref:
                        reg = reg + ((p - l2sp_ref[name]) ** 2).mean()
                loss = loss + l2sp_alpha * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                decay = 0.94 if n_sup <= 30 else 0.975
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pm, alpha=1.0 - decay)
        sched.step()

        if val_idx and ep >= 15 and ((ep + 1) % val_every == 0 or ep == epochs - 1):
            ema.eval()
            with torch.no_grad():
                vo = ema(b_va, aug=False)
                sc_list = []
                for pk, yk, sc in [("ys", "y_ys", 300.0), ("uts", "y_uts", 300.0), ("el", "y_el", 10.0)]:
                    yt = b_va[yk]
                    fm = torch.isfinite(yt)
                    if fm.sum() >= 3:
                        sc_list.append(torch.sqrt(((vo[pk][fm] - yt[fm]) / sc).pow(2).mean()).item())
                vs = float(np.mean(sc_list)) if sc_list else 1e9
            if vs < best_val - 1e-4:
                best_val = vs
                best_state = copy.deepcopy(ema.state_dict())
                no_imp = 0
            else:
                no_imp += val_every
                if no_imp >= 25:
                    break

    if val_idx:
        ema.load_state_dict(best_state)
    return ema


def predict_with_graph_icl(
    model,
    graphs,
    support_indices: list,
    query_indices: list,
    device: str = "cuda",
    top_k: int = 8,
    temp: float = 0.18,
    alpha_blend: float = 0.35,
):
    q_pred = predict_model(model, graphs, query_indices, device=device, return_latent=True)
    if len(support_indices) == 0:
        return q_pred

    s_pred = predict_model(model, graphs, support_indices, device=device, return_latent=True)
    Z_s = s_pred["latent"]
    Z_q = q_pred["latent"]

    Z_s_n = Z_s / np.maximum(np.linalg.norm(Z_s, axis=1, keepdims=True), 1e-8)
    Z_q_n = Z_q / np.maximum(np.linalg.norm(Z_q, axis=1, keepdims=True), 1e-8)
    sim = Z_q_n @ Z_s_n.T

    s_homT = np.array([graphs[i]["test_ctx"][1].item() for i in support_indices])
    q_homT = np.array([graphs[i]["test_ctx"][1].item() for i in query_indices])
    s_tm = np.array([graphs[i]["test_mode"] for i in support_indices])
    q_tm = np.array([graphs[i]["test_mode"] for i in query_indices])

    dt_pen = -0.8 * np.abs(q_homT[:, None] - s_homT[None, :])
    tm_bonus = 0.15 * (q_tm[:, None] == s_tm[None, :]).astype(np.float64)
    score_mat = sim + dt_pen + tm_bonus

    out = dict(q_pred)
    for tgt_key, pred_key, clip_lo in [("y_ys", "ys", 10.0), ("y_uts", "uts", 10.0), ("y_el", "el", 0.0)]:
        y_sup = np.array([graphs[i][tgt_key] for i in support_indices], dtype=np.float64)
        valid_s = np.isfinite(y_sup)
        if valid_s.sum() < 2:
            continue
        res_s = y_sup[valid_s] - s_pred[pred_key][valid_s]
        sc_sub = score_mat[:, valid_s]
        k_eff = min(top_k, sc_sub.shape[1])
        corr = np.zeros(len(query_indices), dtype=np.float64)
        for qi in range(len(query_indices)):
            row = sc_sub[qi]
            top_idx = np.argpartition(row, -k_eff)[-k_eff:]
            top_sc = row[top_idx]
            logits = (top_sc - np.max(top_sc)) / temp
            w = np.exp(logits)
            w = w / np.sum(w)
            max_cos = float(np.max(sim[qi, valid_s][top_idx]))
            gate = alpha_blend * max(0.0, min(1.0, (max_cos - 0.1) / 0.7))
            corr[qi] = gate * float(np.sum(w * res_s[top_idx]))
        out[pred_key] = np.maximum(q_pred[pred_key] + corr, clip_lo)

    out["uts"] = np.maximum(out["uts"], out["ys"])
    return out


def train_tabular_resnet(
    X_all: np.ndarray,
    graphs,
    train_indices,
    test_indices,
    epochs: int = 120,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    seed: int = 42,
    device: str = "cuda",
):
    seed_everything(seed)
    tr_idx, val_idx = split_train_val_by_group(graphs, train_indices, val_frac=0.15, seed=seed)

    scaler = StandardScaler()
    X_tr = np.clip(scaler.fit_transform(np.nan_to_num(X_all[tr_idx], nan=0.0)), -8.0, 8.0)
    X_va = np.clip(scaler.transform(np.nan_to_num(X_all[val_idx], nan=0.0)), -8.0, 8.0) if val_idx else None
    X_te = np.clip(scaler.transform(np.nan_to_num(X_all[test_indices], nan=0.0)), -8.0, 8.0)

    y_ys_tr = torch.tensor([graphs[i]["y_ys"] for i in tr_idx], dtype=torch.float32, device=device)
    y_uts_tr = torch.tensor([graphs[i]["y_uts"] for i in tr_idx], dtype=torch.float32, device=device)
    y_el_tr = torch.tensor([graphs[i]["y_el"] for i in tr_idx], dtype=torch.float32, device=device)
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=device) if X_va is not None else None

    model = TabularResNet(in_dim=X_all.shape[1], hidden_dim=256, n_blocks=3, dropout=0.15, use_phys_constraint=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    best_state = copy.deepcopy(model.state_dict())
    best_val = 1e9
    no_imp = 0
    rng = np.random.RandomState(seed)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(tr_idx))
        for start in range(0, len(tr_idx), batch_size):
            sl = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            out = model(X_tr_t[sl])
            loss = out["ys"].sum() * 0.0
            for pk, yt, sc in [("ys", y_ys_tr[sl], 300.0), ("uts", y_uts_tr[sl], 300.0), ("el", y_el_tr[sl], 10.0)]:
                m = torch.isfinite(yt)
                if m.any():
                    loss = loss + F.smooth_l1_loss((out[pk][m] - yt[m]) / sc, torch.zeros_like(yt[m]), beta=0.5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            opt.step()
        sched.step()

        if val_idx and ep >= 12 and ((ep + 1) % 3 == 0 or ep == epochs - 1):
            model.eval()
            with torch.no_grad():
                vo = model(X_va_t)
                vp = {k: v.cpu().numpy() for k, v in vo.items()}
            vs = combined_val_score(graphs, val_idx, vp)
            if vs < best_val - 1e-4:
                best_val = vs
                best_state = copy.deepcopy(model.state_dict())
                no_imp = 0
            else:
                no_imp += 3
                if no_imp >= 24:
                    break

    if val_idx:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        to = model(torch.tensor(X_te, dtype=torch.float32, device=device))
        return {k: v.cpu().numpy() for k, v in to.items()}
