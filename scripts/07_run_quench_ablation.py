#!/usr/bin/env python3
"""Five-seed quench-only phase-state retention ablation across assessed-domain multi-step schedules."""

import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / ".pydeps"))
sys.path.insert(0, str(BASE_DIR / ".pydeps_v4"))
sys.path.insert(0, str(BASE_DIR / "src"))

import train_utils_v6 as tu6
from thermopro.batch_utils import split_train_val_by_group
from analyze_v8_discovery import doi_bootstrap_rmse_diff

D_DIR = BASE_DIR / "data/alloyproc"
OUT_V8 = BASE_DIR / "results"


def make_quench_retained_bank(graphs, base_bank):
    """
    Replace ONLY QUENCH_COOL step embeddings in `th_step_phys` (keeping `th_summary` untouched,
    exactly parallel to `step_shuffle`) with the preceding step's equilibrium phase state:
      - pf_steps[si] = pf_steps[si - 1]   (retained supersaturated high-T phase fraction)
      - df_steps[si] = 0                  (zero equilibrium phase change during rapid quench)
      - [dT_sv, dT_so, dT_mt, gm][si] = previous step's thermal regime
      - if si+1 < L_i: recompute df_steps[si + 1] = pf_steps[si + 1] - pf_steps[si]
    """
    bk = dict(base_bank)
    sp = bk["th_step_phys"].clone()
    plen = bk["proc_len"].cpu().numpy()
    n_q_replaced = 0
    n_samples_with_q = 0
    for bi, g in enumerate(graphs):
        stypes = g.get("step_types", [])
        L_i = min(int(plen[bi]), len(stypes), sp.shape[1])
        hit = False
        for si in range(1, L_i):
            if str(stypes[si]).upper() == "QUENCH_COOL":
                sp[bi, si, :8] = sp[bi, si - 1, :8]
                sp[bi, si, 8:16] = 0.0
                sp[bi, si, 16:20] = sp[bi, si - 1, 16:20]
                if si + 1 < L_i:
                    sp[bi, si + 1, 8:16] = sp[bi, si + 1, :8] - sp[bi, si, :8]
                n_q_replaced += 1
                hit = True
        if hit:
            n_samples_with_q += 1
    bk["th_step_phys"] = sp
    print(f"[QUENCH-RETAINED BANK] Replaced {n_q_replaced:,} QUENCH_COOL steps across {n_samples_with_q:,} records!", flush=True)
    return bk, n_q_replaced, n_samples_with_q


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--data-dir", default=str(BASE_DIR / "data/alloyproc"))
    ap.add_argument("--out-dir", default=str(BASE_DIR / "results"))
    ap.add_argument("--tag", default="v8")
    ap.add_argument("--thermo-ckpt", default=str(BASE_DIR / "checkpoints/thermonet_v7_production.pt"))
    args = ap.parse_args()

    d_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    tag = args.tag
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    csv_p = d_dir / f"tabular_features_{tag}.csv"
    orig_loader = tu6.load_raw_phys_rt_matrix
    tu6.load_raw_phys_rt_matrix = lambda m, csv_path=None: orig_loader(m, csv_path=csv_p if csv_path is None else csv_path)
    tu6._ensure_cudnn_ok(device)

    graphs = torch.load(d_dir / f"dataset_graphs_{tag}.pt", weights_only=False)
    splits = json.loads((d_dir / f"splits_{tag}.json").read_text(encoding="utf-8"))
    meta = json.loads((d_dir / f"feature_metadata_{tag}.json").read_text(encoding="utf-8"))
    thermo_ckpt = args.thermo_ckpt

    s4g = splits["suite_4g_clean_deconfounded"]["assessed_tdb_domain"]
    tr_idx = s4g["train_le2_steps"]
    te_idx = s4g["test_ge3_steps_all"]

    orig_get_bank = tu6.get_thermo_augmented_bank
    q_stats = {}

    def _quench_bank(gs, m_meta, t_ck, device="cuda:0", use_thermo=True):
        base_bk = orig_get_bank(gs, m_meta, t_ck, device=device, use_thermo=use_thermo)
        if use_thermo and "th_step_phys" in base_bk:
            q_bk, nq, ns = make_quench_retained_bank(gs, base_bk)
            q_stats["n_quench_steps_replaced"] = nq
            q_stats["n_records_with_quench"] = ns
            return q_bk
        return base_bk

    tu6.get_thermo_augmented_bank = _quench_bank
    try:
        p = tu6.train_predict_ensemble_v6(
            graphs, tr_idx, te_idx, meta, thermo_ckpt=thermo_ckpt,
            seeds=(42, 43, 44, 45, 46), epochs=90, device=device,
        )
    finally:
        tu6.get_thermo_augmented_bank = orig_get_bank

    ys_q = p["ys"]
    uts_q = p["uts"]
    np.savez_compressed(out_dir / "oof_v9_4g_assessed_quench_retained.npz", all_test_idx=np.array(te_idx), ys=ys_q, uts=uts_q)

    # Compare directly against Full 5-seed, Step-Shuffled 5-seed, and No-ThermoNet!
    zf = np.load(out_dir / "oof_v8_4g_assessed_tdb_domain_5seed.npz")
    zs = np.load(out_dir / "oof_v8_4g_assessed_tdb_domain_step_shuffle.npz")
    zn = np.load(out_dir / "oof_v8_4g_assessed_tdb_domain_nothermo.npz")
    m_i = {int(g): pos for pos, g in enumerate(zf["all_test_idx"])}
    m_q = {int(g): pos for pos, g in enumerate(te_idx)}

    res = {"quench_bank_stats": q_stats}
    for sk, k_sp in [("all_ge3", "test_ge3_steps_all"),
                     ("unseen_ge3", "test_ge3_steps_unseen_groups"),
                     ("strict_doi_comp_ge3", "test_ge3_steps_strict_doi_comp")]:
        sl = s4g[k_sp]
        pf = [m_i[i] for i in sl]; pq = [m_q[i] for i in sl]
        yt = np.array([graphs[i]["y_ys"] for i in sl], dtype=float)
        res[sk] = {
            "n_test_with_quench": int(sum(1 for i in sl if any(str(st).upper() == "QUENCH_COOL" for st in graphs[i].get("step_types", [])))),
            "QuenchRetained_vs_Full": doi_bootstrap_rmse_diff(graphs, sl, yt, ys_q[pq], zf["ys"][pf]),
            "QuenchRetained_vs_StepShuffled": doi_bootstrap_rmse_diff(graphs, sl, yt, ys_q[pq], zs["ys"][pf]),
            "QuenchRetained_vs_NoThermo": doi_bootstrap_rmse_diff(graphs, sl, yt, ys_q[pq], zn["ys"][pf]),
        }
    out_p = out_dir / "quench_retention_ablation.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p}")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
