#!/usr/bin/env python3
"""Stage-1 pretraining for the ThermoPro-Eq graph transformer encoder and scaling curves."""

import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import copy
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from build_dataset import load_physics_tables, build_element_graph_and_globals
from build_dataset_v4 import compute_extra_global_physics
from data_curation_v4 import estimate_alloy_Tm_K
from thermopro.models import ThermoNet_v6


def build_thermo_tensors(pretrain_dir: Path, cache_path: Path):
    """Featurize all 60,000+ PyCalphad compositions into exact same composition-graph tensors as build_dataset_v5/v6!"""
    if cache_path.exists():
        print(f"[Cache] Loading pre-featurized thermodynamic tensor bank from {cache_path}...", flush=True)
        return torch.load(cache_path, weights_only=False)

    t0 = time.time()
    miedema_pair, el_props = load_physics_tables(BASE_DIR / "data/raw")
    arr = np.load(pretrain_dir / "calphad_pretrain_arrays.npz")
    metas = [json.loads(l) for l in open(pretrain_dir / "calphad_pretrain_meta.jsonl", encoding="utf-8")]
    N = len(metas)
    print(f"[Featurize] Building composition graphs for {N:,} PyCalphad trajectories...", flush=True)

    # Probe exact feature dims from first composition (17 node dims, 8 edge dims, 20 global dims!)
    c0 = metas[0]["comp_at"]
    _, cx0, ei0, ea0, gc14_0, _ = build_element_graph_and_globals(c0, miedema_pair, el_props)
    ex6_0, _ = compute_extra_global_physics(c0, float(estimate_alloy_Tm_K(c0)), miedema_pair, el_props)
    gc0 = np.concatenate([gc14_0, ex6_0], axis=0)
    max_el = max(8, max(len(m["comp_at"]) for m in metas))
    nd = cx0.shape[-1]
    ed = ea0.shape[-1]
    gd = gc0.shape[-1]

    comp_x = np.zeros((N, max_el, nd), dtype=np.float32)
    comp_ea = np.zeros((N, max_el, max_el, ed), dtype=np.float32)
    comp_mask = np.zeros((N, max_el), dtype=np.bool_)
    global_comp = np.zeros((N, gd), dtype=np.float32)
    T_m_est = np.zeros((N,), dtype=np.float32)
    subsys_keys = []
    mcs = []

    for i, m in enumerate(metas):
        c_at = m["comp_at"]
        tm_k = float(estimate_alloy_Tm_K(c_at))
        _, cx, ei, ea, gc14, _ = build_element_graph_and_globals(c_at, miedema_pair, el_props)
        ex6, _ = compute_extra_global_physics(c_at, tm_k, miedema_pair, el_props)
        k = min(cx.shape[0], max_el)
        comp_x[i, :k] = cx[:k]
        # Exact same orientation as train_utils.build_dense_tensor_bank: comp_ea[i, dst, src] = ea
        valid_e = (ei[0] < k) & (ei[1] < k)
        comp_ea[i, ei[1][valid_e], ei[0][valid_e]] = ea[valid_e]
        comp_mask[i, :k] = True
        global_comp[i] = np.concatenate([gc14, ex6], axis=0)
        T_m_est[i] = tm_k
        subsys_keys.append(m["metal_class"] + "::" + "-".join(sorted(c_at.keys())))
        mcs.append(m["metal_class"])
        if (i + 1) % 15000 == 0:
            print(f"  featurized {i+1:,}/{N:,} in {time.time()-t0:.1f}s", flush=True)

    bank = {
        "comp_x": torch.from_numpy(comp_x),
        "comp_edge_attr": torch.from_numpy(comp_ea),
        "comp_mask": torch.from_numpy(comp_mask),
        "global_comp": torch.from_numpy(global_comp),
        "T_m_K": torch.from_numpy(T_m_est),
        "T_K": torch.from_numpy(arr["T_K"].astype(np.float32)),
        "pf": torch.from_numpy(arr["pf"].astype(np.float32)),
        "gm": torch.from_numpy(arr["gm"].astype(np.float32)),
        "conv": torch.from_numpy(arr["conv"].astype(np.bool_)),
        "crit": torch.from_numpy(arr["crit"].astype(np.float32)),  # [T_sol, T_liq, T_solvus, T_mat, f_ppt_max]
        "subsys_keys": subsys_keys,
        "metal_classes": mcs,
    }
    torch.save(bank, cache_path)
    print(f"[Saved] Featurized {N:,} PyCalphad trajectories -> {cache_path} in {time.time()-t0:.1f}s", flush=True)
    return bank


def make_splits(bank, seed=42):
    """Strict 3-way split: 15% Unseen Element-Subsystems (OOD) + 10% Held-Out Comps (IID) + 75% Train."""
    rng = np.random.RandomState(seed)
    sub_keys = bank["subsys_keys"]
    mcs = bank["metal_classes"]
    by_mc_sub = {}
    for sk, mc in zip(sub_keys, mcs):
        by_mc_sub.setdefault(mc, set()).add(sk)

    ood_subs = set()
    for mc, sset in sorted(by_mc_sub.items()):
        slist = sorted(sset)
        rng.shuffle(slist)
        n_ood = max(2, int(round(0.15 * len(slist))))
        ood_subs.update(slist[:n_ood])

    ood_idx, rem_idx = [], []
    for i, sk in enumerate(sub_keys):
        (ood_idx if sk in ood_subs else rem_idx).append(i)

    rng.shuffle(rem_idx)
    n_iid = int(round(0.10 * len(rem_idx)))
    iid_idx = rem_idx[:n_iid]
    tr_idx = rem_idx[n_iid:]
    return np.array(tr_idx, dtype=np.int64), np.array(iid_idx, dtype=np.int64), np.array(ood_idx, dtype=np.int64), sorted(ood_subs)


def compute_thermo_loss(out, pf_t, gm_t, conv_t, crit_t):
    # 1. Equilibrium 8-channel phase simplex: KL divergence + L1 fraction error
    log_p = F.log_softmax(out["phase_logits"], dim=-1)
    p = out["phase_probs"]
    m_c = conv_t.float()  # [B, 15]
    denom = m_c.sum().clamp(min=1.0)
    # Soft cross-entropy / KL on valid simplex points
    ce = -(pf_t * log_p).sum(dim=-1)
    ent = -(pf_t * torch.log(pf_t.clamp(min=1e-7))).sum(dim=-1)
    kl = ((ce - ent) * m_c).sum() / denom
    l1_ph = (torch.abs(p - pf_t).mean(dim=-1) * m_c).sum() / denom

    # 2. Molar Gibbs free energy GM(T) (kJ/mol)
    m_gm = conv_t & torch.isfinite(gm_t)
    if m_gm.any():
        loss_gm = F.smooth_l1_loss(out["gm_pred"][m_gm] / 50.0, gm_t[m_gm] / 50.0, beta=0.5)
    else:
        loss_gm = torch.tensor(0.0, device=pf_t.device)

    # 3. Critical transformation temperatures [T_sol, T_liq, T_solvus, T_matrix, f_ppt_max]
    crit_p = out["crit"]
    scales = [200.0, 200.0, 250.0, 250.0, 0.25]
    loss_crit = torch.tensor(0.0, device=pf_t.device)
    for ci, sc in enumerate(scales):
        mc = torch.isfinite(crit_t[:, ci])
        if mc.any():
            loss_crit = loss_crit + F.smooth_l1_loss(crit_p[mc, ci] / sc, crit_t[mc, ci] / sc, beta=0.5)

    return kl + 2.5 * l1_ph + 0.35 * loss_gm + 0.45 * loss_crit


@torch.no_grad()
def evaluate_thermo(model, bank_gpu, idx_np, batch_size=512):
    model.eval()
    idx_t = torch.from_numpy(idx_np).to(bank_gpu["comp_x"].device)
    N = len(idx_np)
    ph_ae, ph_sq, dom_ok, dom_tot = 0.0, 0.0, 0, 0
    gm_ae, gm_cnt = 0.0, 0
    crit_ae = [[] for _ in range(5)]
    tot_pts = 0

    for s in range(0, N, batch_size):
        b_i = idx_t[s : s + batch_size]
        o = model(
            bank_gpu["comp_x"][b_i], bank_gpu["comp_edge_attr"][b_i],
            bank_gpu["comp_mask"][b_i], bank_gpu["global_comp"][b_i],
            bank_gpu["T_K"][b_i], bank_gpu["T_m_K"][b_i],
        )
        pf_t = bank_gpu["pf"][b_i]
        conv = bank_gpu["conv"][b_i]
        gm_t = bank_gpu["gm"][b_i]
        cr_t = bank_gpu["crit"][b_i]

        p = o["phase_probs"]
        diff = (p - pf_t)[conv]
        ph_ae += float(diff.abs().sum().item())
        ph_sq += float((diff ** 2).sum().item())
        tot_pts += int(conv.sum().item()) * 8

        dom_ok += int((p[conv].argmax(dim=-1) == pf_t[conv].argmax(dim=-1)).sum().item())
        dom_tot += int(conv.sum().item())

        mg = conv & torch.isfinite(gm_t)
        if mg.any():
            gm_ae += float((o["gm_pred"][mg] - gm_t[mg]).abs().sum().item())
            gm_cnt += int(mg.sum().item())

        for ci in range(5):
            mc = torch.isfinite(cr_t[:, ci])
            if mc.any():
                crit_ae[ci].append((o["crit"][mc, ci] - cr_t[mc, ci]).abs().cpu().numpy())

    c_names = ["T_solidus_K_MAE", "T_liquidus_K_MAE", "T_solvus_K_MAE", "T_matrix_K_MAE", "f_ppt_max_MAE"]
    res = {
        "n_alloys": int(N),
        "phase_MAE": round(ph_ae / max(tot_pts, 1), 5),
        "phase_RMSE": round(math.sqrt(ph_sq / max(tot_pts, 1)), 5),
        "dominant_phase_acc_pct": round(100.0 * dom_ok / max(dom_tot, 1), 2),
        "GM_kJ_mol_MAE": round(gm_ae / max(gm_cnt, 1), 3),
    }
    for ci, cn in enumerate(c_names):
        if crit_ae[ci]:
            res[cn] = round(float(np.mean(np.concatenate(crit_ae[ci]))), 3)
        else:
            res[cn] = float("nan")
    return res


def train_one_scale(bank_gpu, tr_pool, iid_idx, ood_idx, n_train, epochs, batch_size, lr, device, save_path=None, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    if n_train < len(tr_pool):
        tr_idx = rng.choice(tr_pool, size=n_train, replace=False)
    else:
        tr_idx = tr_pool.copy()

    model = ThermoNet_v6(
        comp_node_dim=bank_gpu["comp_x"].shape[-1],
        comp_edge_dim=bank_gpu["comp_edge_attr"].shape[-1],
        global_comp_dim=bank_gpu["global_comp"].shape[-1],
        d_model=224, n_comp_layers=4, n_thermo_layers=2, n_heads=8, dropout=0.07,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    tr_t = torch.from_numpy(tr_idx).to(device)
    best_val, best_sd = 1e18, copy.deepcopy(model.state_dict())
    t0 = time.time()

    for ep in range(epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=device)]
        for s in range(0, len(perm), batch_size):
            b_i = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            o = model(
                bank_gpu["comp_x"][b_i], bank_gpu["comp_edge_attr"][b_i],
                bank_gpu["comp_mask"][b_i], bank_gpu["global_comp"][b_i],
                bank_gpu["T_K"][b_i], bank_gpu["T_m_K"][b_i],
                el_drop_p=0.04,
            )
            loss = compute_thermo_loss(o, bank_gpu["pf"][b_i], bank_gpu["gm"][b_i], bank_gpu["conv"][b_i], bank_gpu["crit"][b_i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            ev_i = evaluate_thermo(model, bank_gpu, iid_idx)
            if ev_i["phase_MAE"] < best_val:
                best_val = ev_i["phase_MAE"]
                best_sd = copy.deepcopy(model.state_dict())
            if (ep + 1) % 20 == 0 or ep == epochs - 1:
                ev_o = evaluate_thermo(model, bank_gpu, ood_idx)
                print(
                    f"    [N={len(tr_idx):5d} ep={ep+1:3d}/{epochs} {time.time()-t0:5.1f}s] "
                    f"IID: phMAE={ev_i['phase_MAE']:.4f} domAcc={ev_i['dominant_phase_acc_pct']:.1f}% Tsol={ev_i['T_solidus_K_MAE']:.1f}K | "
                    f"OOD-UnseenSys: phMAE={ev_o['phase_MAE']:.4f} domAcc={ev_o['dominant_phase_acc_pct']:.1f}% Tsol={ev_o['T_solidus_K_MAE']:.1f}K",
                    flush=True,
                )

    model.load_state_dict(best_sd)
    ev_iid = evaluate_thermo(model, bank_gpu, iid_idx)
    ev_ood = evaluate_thermo(model, bank_gpu, ood_idx)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": best_sd,
            "n_params": n_params,
            "n_train": int(len(tr_idx)),
            "iid_metrics": ev_iid,
            "ood_unseen_subsystems_metrics": ev_ood,
        }, save_path)
        print(f"  [SAVED] ThermoNet_v6 ({n_params:,} params, N={len(tr_idx):,}) -> {save_path}", flush=True)
    return {"n_train": int(len(tr_idx)), "n_params": n_params, "iid": ev_iid, "ood_unseen_subsystems": ev_ood}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--scales", default="1000,5000,15000,full")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--full-all", action="store_true", help="Also train final production checkpoint on 100% of trajectories")
    args = ap.parse_args()

    pre_dir = BASE_DIR / "data/calphad_pretrain"
    ckpt_dir = BASE_DIR / "checkpoints"
    out_dir = BASE_DIR / "results"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = build_thermo_tensors(pre_dir, pre_dir / "calphad_pretrain_bank.pt")
    tr_pool, iid_idx, ood_idx, ood_subs = make_splits(bank, seed=42)
    print(f"[Splits] Train pool={len(tr_pool):,} | IID Val={len(iid_idx):,} | OOD Unseen-Subsystems={len(ood_idx):,} ({len(ood_subs)} unseen chemistries)", flush=True)

    dev = torch.device(args.device)
    bank_gpu = {k: v.to(dev) for k, v in bank.items() if isinstance(v, torch.Tensor)}

    scaling_res = {"n_total": len(bank["subsys_keys"]), "n_ood_subsystems": len(ood_subs), "ood_subsystems_sample": ood_subs[:15], "scales": {}}
    for sc_s in args.scales.split(","):
        sc_s = sc_s.strip()
        n_tr = len(tr_pool) if sc_s == "full" else min(int(sc_s), len(tr_pool))
        ep_s = args.epochs if n_tr >= 15000 else max(args.epochs, 100)
        ck_p = ckpt_dir / f"thermonet_v6_N{sc_s}.pt"
        print(f"\n=== THERMO SCALING LAW RUN: scale={sc_s} (N={n_tr:,}, epochs={ep_s}) ===", flush=True)
        res = train_one_scale(bank_gpu, tr_pool, iid_idx, ood_idx, n_tr, ep_s, args.batch_size, 1.5e-3, dev, save_path=ck_p)
        scaling_res["scales"][sc_s] = res

    if args.full_all:
        # Train final production checkpoint on 95% of ALL trajectories (5% monitor) for downstream fine-tuning!
        all_idx = np.arange(len(bank["subsys_keys"]), dtype=np.int64)
        rng = np.random.RandomState(123)
        rng.shuffle(all_idx)
        n_val = int(0.05 * len(all_idx))
        print(f"\n=== PRODUCTION THERMONET_V6 (95% ALL {len(all_idx)-n_val:,} TRAJECTORIES) ===", flush=True)
        prod_res = train_one_scale(
            bank_gpu, all_idx[n_val:], all_idx[:n_val], ood_idx, len(all_idx) - n_val,
            epochs=args.epochs, batch_size=args.batch_size, lr=1.5e-3, device=dev,
            save_path=ckpt_dir / "thermonet_v6_production.pt", seed=123,
        )
        scaling_res["production_95pct"] = prod_res

    (out_dir / "v6_thermo_scaling_laws.json").write_text(json.dumps(scaling_res, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved scaling laws -> {out_dir / 'v6_thermo_scaling_laws.json'}", flush=True)


if __name__ == "__main__":
    main()
