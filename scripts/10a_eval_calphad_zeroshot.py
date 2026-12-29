#!/usr/bin/env python3
"""Zero-shot PyCalphad (pdens=4000) evaluation of ThermoPro-Eq on 60 unseen 2025-2026 alloys."""

import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / ".pydeps"))
sys.path.insert(0, str(BASE_DIR / ".pydeps_v4"))
sys.path.insert(0, str(BASE_DIR / "src"))

from generate_calphad_pretrain import _get_db, _select_active_phases
from thermopro.phase_channels import CH_LIQUID, PHASE_CHANNELS, classify_phase_channel, verify_channel_mapping
from run_v8_calphad_unseen_validation import comp_l1_dist, eval_thermonet_on_comp, select_strictly_assessed_tdb

TDB_FILES = {
    "mc_fe": "mc_fe_v2062_clean.tdb",
    "mc_ni": "mc_ni_v2036_clean.tdb",
    "mc_al": "mc_al_v2037_clean.tdb",
    "cost507": "COST507-modified.tdb",
}


def run_one_unseen_alloy_v11(job):
    from pycalphad import equilibrium, variables as v

    idx, sample_id, mc, tdb_key, comp_upper, T_m_K = job
    try:
        db = _get_db(TDB_FILES[tdb_key])
        els = sorted(comp_upper.keys())
        comps = els + ["VA"]
        if not all(e in set(db.elements) for e in comps):
            return None
        phases = _select_active_phases(db, els, mc, max_phases=16)
        if not phases or "LIQUID" not in phases:
            return None

        if mc == "aluminum":
            t_lo, t_hi = 350.0, 1080.0
        else:
            t_lo = max(450.0, 0.30 * T_m_K)
            t_hi = min(2450.0, max(1.22 * T_m_K, 1950.0))
        T_grid = np.linspace(t_lo, t_hi, 15).tolist()

        els_sorted = sorted(els, key=lambda e: comp_upper[e])
        conds = {v.P: 101325.0, v.N: 1.0, v.T: T_grid}
        for e in els_sorted[:-1]:
            conds[v.X(e)] = float(np.clip(comp_upper[e], 1e-5, 0.999))

        t0 = time.perf_counter()
        eq = equilibrium(db, comps, phases, conds, calc_opts={"pdens": 4000})
        dt = time.perf_counter() - t0

        pf = np.zeros((15, 8), dtype=np.float32)
        conv = np.zeros((15,), dtype=np.bool_)
        raw_phases_per_T = []
        ph_arr, np_arr, x_arr = eq.Phase.values, eq.NP.values, eq.X.values
        comp_coords = [str(cc).upper() for cc in eq.X.coords["component"].values]
        int_idxs = [ci for ci, cn in enumerate(comp_coords) if cn in ("C", "N", "B")]
        t_axis = list(eq.NP.dims).index("T")
        xt_axis = list(eq.X.dims).index("T")

        for ti in range(15):
            sl = [0] * np_arr.ndim
            sl[t_axis] = ti
            sl_p = tuple(slice(None) if d == "vertex" else sl[k] for k, d in enumerate(eq.NP.dims))
            pnames, nps = np.atleast_1d(ph_arr[sl_p]), np.atleast_1d(np_arr[sl_p])

            sl_x = [0] * x_arr.ndim
            sl_x[xt_axis] = ti
            sl_xp = tuple(slice(None) if d in ("vertex", "component") else sl_x[k] for k, d in enumerate(eq.X.dims))
            x_slice = x_arr[sl_xp]

            tot_np, vec = 0.0, np.zeros(8, dtype=np.float64)
            raw_d = {}
            for vi, (pn, nv) in enumerate(zip(pnames, nps)):
                pn_s = str(pn).strip()
                if pn_s and pn_s != "nan" and np.isfinite(nv) and float(nv) > 1e-6:
                    x_int = sum(float(x_slice[vi, ci]) for ci in int_idxs if np.isfinite(x_slice[vi, ci]) and float(x_slice[vi, ci]) > 0)
                    vec[classify_phase_channel(pn_s, mc, x_interstitial=x_int)] += float(nv)
                    lbl = f"{pn_s}[MC]" if (pn_s.upper().startswith("FCC_A1") and x_int >= 0.15) else (
                        f"{pn_s}[M2C]" if (pn_s.upper().startswith("HCP_A3") and x_int >= 0.12) else pn_s
                    )
                    raw_d[lbl] = round(raw_d.get(lbl, 0.0) + float(nv), 4)
                    tot_np += float(nv)
            if tot_np > 0.85:
                pf[ti] = (vec / tot_np).astype(np.float32)
                conv[ti] = True
                raw_phases_per_T.append({k: round(val / tot_np, 4) for k, val in raw_d.items()})
            else:
                raw_phases_per_T.append({})
        if conv.sum() < 10:
            return None

        liq = pf[:, CH_LIQUID]
        ppt = pf[:, 4:8].sum(axis=1)
        valid_t = np.where(conv)[0]
        liq_on = [i for i in valid_t if liq[i] > 0.02]
        t_sol, truncated = None, False
        if liq_on:
            i0 = liq_on[0]
            t_sol = float(T_grid[i0]) if i0 == 0 else float(0.5 * (T_grid[i0 - 1] + T_grid[i0]))
        else:
            truncated = True
        solid_m = conv & (liq < 0.05)
        f_ppt_max = float(np.max(ppt[solid_m])) if solid_m.any() else 0.0
        ppt_on = [i for i in valid_t if ppt[i] > 0.02 and liq[i] < 0.05]
        t_solvus = float(T_grid[ppt_on[-1]]) if ppt_on else None
        if t_solvus is not None and t_sol is not None:
            t_solvus = min(t_solvus, t_sol)

        return {
            "idx": int(idx), "sample_id": sample_id, "metal_class": mc, "tdb_key": tdb_key,
            "comp_tdb": comp_upper, "T_grid_K": T_grid, "pf": pf.tolist(), "conv": conv.tolist(),
            "raw_phases_per_T": raw_phases_per_T,
            "T_solidus_K": round(t_sol, 1) if t_sol is not None else None,
            "T_solvus_K": round(t_solvus, 1) if t_solvus is not None else None,
            "T_solidus_truncated": truncated,
            "f_ppt_max": round(f_ppt_max, 4),
            "calphad_wall_sec": round(dt, 2),
        }
    except Exception:
        return None


def main():
    verify_channel_mapping()
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--thermo-ckpt", default=str(BASE_DIR / "checkpoints/thermopro_eq_production.pt"))
    args = ap.parse_args()

    import torch
    from build_dataset import load_physics_tables
    from models_v6 import ThermoNet_v6
    from audit_tdb_domains_v7 import load_all_tdb_assessed_maps

    d_dir = BASE_DIR / "data/alloyproc"
    out_dir = BASE_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    tdb_maps = load_all_tdb_assessed_maps(BASE_DIR / "data/calphad_tdbs")
    tdb_pairs = {tk: {p for p, phs in pm.items() if "LIQUID" in phs and bool(phs - {"LIQUID"})} for tk, pm in tdb_maps.items()}

    graphs = torch.load(d_dir / "alloyproc_graphs.pt", weights_only=False)
    splits = json.loads((d_dir / "alloyproc_splits.json").read_text(encoding="utf-8"))
    meta = json.loads((d_dir / "alloyproc_feature_metadata.json").read_text(encoding="utf-8"))
    miedema_pair, el_props = load_physics_tables(BASE_DIR / "data/raw")

    tr_idx = splits["prospective_2025_2026_blind"]["train_clean_hist_le2024"]
    prosp_idx = splits["prospective_2025_2026_blind"]["test_prosp_2526_all"]

    tr_comps_by_top, seen_gk = {}, set()
    for i in tr_idx:
        gk = graphs[i]["comp_group_key"]
        if gk not in seen_gk:
            seen_gk.add(gk)
            cu = {k.upper(): float(v) for k, v in graphs[i]["comp_at"].items() if float(v) > 1e-4}
            if cu:
                tr_comps_by_top.setdefault(max(cu.items(), key=lambda x: x[1])[0], []).append(cu)

    cal_comps_by_top = {}
    with open(BASE_DIR / "data/calphad_pretrain/calphad_assessed_trajectories_42653_meta.jsonl", encoding="utf-8") as fm:
        for line in fm:
            rec = json.loads(line)
            c = rec.get("comp_at") or rec.get("comp") or {}
            cu = {k.upper(): float(v) for k, v in c.items() if float(v) > 1e-4}
            if cu:
                cal_comps_by_top.setdefault(max(cu.items(), key=lambda x: x[1])[0], []).append(cu)

    cands_by_mc, used_gk = {}, set()
    for i in prosp_idx:
        g = graphs[i]
        mc = g["metal_class"]
        if mc not in ("steel", "nickel_superalloy", "hea", "aluminum"):
            continue
        gk = g["comp_group_key"]
        if gk in used_gk:
            continue
        tdb_k, comp_u, dropped_pct, dropped_els = select_strictly_assessed_tdb(g["comp_at"], mc, tdb_pairs)
        if tdb_k is None:
            continue
        c_full = {k.upper(): float(v) for k, v in g["comp_at"].items() if float(v) > 1e-4}
        top_e = max(comp_u.items(), key=lambda x: x[1])[0]
        d_mech_full = min((comp_l1_dist(c_full, tc) for tc in tr_comps_by_top.get(top_e, [])), default=2.0)
        d_cal_full = min((comp_l1_dist(c_full, cc) for cc in cal_comps_by_top.get(top_e, [])), default=2.0)
        d_cal_tdb = min((comp_l1_dist(comp_u, cc) for cc in cal_comps_by_top.get(top_e, [])), default=2.0)

        thr_m = 0.012 if mc == "aluminum" else 0.05
        thr_c = 0.012 if mc == "aluminum" else 0.04
        if d_mech_full < thr_m or d_cal_tdb < thr_c:
            continue
        used_gk.add(gk)
        cands_by_mc.setdefault(mc, []).append((dropped_pct, d_mech_full, d_cal_full, d_cal_tdb, dropped_els, i, g, tdb_k, comp_u))

    selected = []
    for mc in ("steel", "nickel_superalloy", "hea", "aluminum"):
        lst = sorted(cands_by_mc.get(mc, []), key=lambda x: (0 if x[0] <= 2.0 else 1, x[0] if x[0] > 2.0 else 0.0, -(x[1] + x[3])))
        selected.extend(lst[: args.per_class + 5])
        print(f"  [Pool {mc:18s}] eligible={len(lst):3d} -> submitting {min(len(lst), args.per_class + 5)}", flush=True)

    jobs, meta_map = [], {}
    for dpct, dm, dcf, dct, dels, i, g, tdb_k, comp_u in selected:
        meta_map[i] = (dpct, round(dm, 4), round(dcf, 4), round(dct, 4), dels)
        jobs.append((i, g["sample_id"], g["metal_class"], tdb_k, comp_u, float(g["T_m_K"])))

    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one_unseen_alloy_v11, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            if r is not None:
                dpct, dm, dcf, dct, dels = meta_map[r["idx"]]
                r["dropped_at_pct"] = dpct
                r["dropped_elements"] = dels
                r["min_L1_dist_to_mech_train"] = dm
                r["min_L1_dist_to_calphad_pretrain_full"] = dcf
                r["min_L1_dist_to_calphad_pretrain_tdb"] = dct
                r["comp_full"] = graphs[r["idx"]]["comp_at"]
                r["alloy_name"] = graphs[r["idx"]]["alloy_name"]
                r["doi"] = graphs[r["idx"]]["doi"]
                results.append(r)

    balanced = []
    for mc in ("steel", "nickel_superalloy", "hea", "aluminum"):
        sub = sorted(
            [r for r in results if r["metal_class"] == mc],
            key=lambda x: (0 if x["dropped_at_pct"] <= 2.0 else 1, -x["min_L1_dist_to_calphad_pretrain_tdb"]),
        )
        balanced.extend(sub[: args.per_class])
    results = balanced
    print(f"[PyCalphad pdens=4000 v11] Balanced clean unseen set: N={len(results)} in {time.time()-t0:.1f}s", flush=True)

    tn = ThermoNet_v6(
        comp_node_dim=meta["comp_node_dim"], comp_edge_dim=meta["comp_edge_dim"],
        global_comp_dim=meta["global_comp_dim"], d_model=224, n_comp_layers=4, n_thermo_layers=2, n_heads=8, dropout=0.0,
    ).to(args.device)
    ck = torch.load(args.thermo_ckpt, map_location="cpu", weights_only=False)
    tn.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck, strict=True)
    tn.eval()

    for r in results:
        pf_t = np.array(r["pf"], dtype=np.float32)
        conv = np.array(r["conv"], dtype=bool)
        pf_m, cr_m = eval_thermonet_on_comp(tn, r["comp_tdb"], r["T_grid_K"], miedema_pair, el_props, meta, args.device)
        r["matched_phase_MAE"] = round(float(np.mean(np.abs(pf_m[conv] - pf_t[conv]))), 4)
        r["matched_dom_ok"] = int(np.sum(pf_m[conv].argmax(axis=-1) == pf_t[conv].argmax(axis=-1)))
        r["matched_dom_tot"] = int(conv.sum())
        r["matched_T_solidus_K"] = round(float(cr_m[0]), 1)
        r["matched_T_solvus_K"] = round(float(cr_m[2]), 1)
        r["matched_f_ppt_max"] = round(float(cr_m[4]), 4)
        r["matched_pf_pred"] = np.round(pf_m, 4).tolist()

        pf_f, cr_f = eval_thermonet_on_comp(tn, r["comp_full"], r["T_grid_K"], miedema_pair, el_props, meta, args.device)
        r["full_phase_MAE"] = round(float(np.mean(np.abs(pf_f[conv] - pf_t[conv]))), 4)
        r["full_dom_ok"] = int(np.sum(pf_f[conv].argmax(axis=-1) == pf_t[conv].argmax(axis=-1)))
        r["full_T_solidus_K"] = round(float(cr_f[0]), 1)
        r["full_f_ppt_max"] = round(float(cr_f[4]), 4)

    def summarize(sub, prefix="matched"):
        if not sub:
            return {}
        ph_mae = float(np.mean([r[f"{prefix}_phase_MAE"] for r in sub]))
        dom_acc = 100.0 * sum(r[f"{prefix}_dom_ok"] for r in sub) / max(sum(r["matched_dom_tot"] for r in sub), 1)
        ts_pairs = [(r["T_solidus_K"], r[f"{prefix}_T_solidus_K"]) for r in sub if r["T_solidus_K"] is not None]
        ts_mae = float(np.mean([abs(a - b) for a, b in ts_pairs])) if ts_pairs else None
        ts_rho, ts_p = stats.spearmanr([a for a, _ in ts_pairs], [b for _, b in ts_pairs]) if len(ts_pairs) >= 5 else (np.nan, np.nan)
        fp_rho, fp_p = stats.spearmanr([r["f_ppt_max"] for r in sub], [r[f"{prefix}_f_ppt_max"] for r in sub]) if len(sub) >= 5 else (np.nan, np.nan)
        return {
            "n": len(sub),
            "n_low_trunc_le2pct": sum(1 for r in sub if r["dropped_at_pct"] <= 2.0),
            "median_dropped_at_pct": round(float(np.median([r["dropped_at_pct"] for r in sub])), 2),
            "n_truncated_Tsol": sum(1 for r in sub if r["T_solidus_truncated"]),
            "n_solvus_gt_solidus": sum(1 for r in sub if r["matched_T_solvus_K"] > r["matched_T_solidus_K"]),
            "phase_MAE": round(ph_mae, 4),
            "dom_phase_acc_pct": round(dom_acc, 2),
            "T_solidus_MAE_K": round(ts_mae, 1) if ts_mae is not None else None,
            "T_solidus_spearman_r": round(float(ts_rho), 4) if np.isfinite(ts_rho) else None,
            "f_ppt_spearman_r": round(float(fp_rho), 4) if np.isfinite(fp_rho) else None,
        }

    low_trunc = [r for r in results if r["dropped_at_pct"] <= 2.0]
    summary = {
        "phase_channels": PHASE_CHANNELS,
        "overall_matched_input": summarize(results, "matched"),
        "overall_full_input": summarize(results, "full"),
        "low_truncation_le2pct_matched_input": summarize(low_trunc, "matched"),
        "by_metal_class_matched_input": {mc: summarize([r for r in results if r["metal_class"] == mc], "matched") for mc in ("steel", "nickel_superalloy", "hea", "aluminum")},
        "alloys": results,
    }
    (out_dir / "calphad_zeroshot_60alloys.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "alloys"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
