#!/usr/bin/env python3
"""Recompute C/N/B-bearing PyCalphad trajectories with interstitial carbide channel routing."""

import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
import math
import os
import sys
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / ".pydeps_v4"))
sys.path.insert(0, str(BASE_DIR / "src"))

import numpy as np
import torch
from pycalphad import Database, equilibrium, variables as v

from thermopro.phase_channels import (
    CH_CARBIDE_NITRIDE,
    CH_FCC,
    CH_HCP,
    CH_LIQUID,
    PHASE_CHANNELS,
    classify_phase_channel,
    verify_channel_mapping,
)

INTERSTITIALS = {"C", "N", "B"}
_DB_CACHE = {}


def _get_db(tdb_name: str):
    if tdb_name not in _DB_CACHE:
        _DB_CACHE[tdb_name] = Database(str(BASE_DIR / "data/calphad_tdbs" / tdb_name))
    return _DB_CACHE[tdb_name]


def _select_active_phases(db, comps_no_va, metal_class, max_phases=14):
    """Exact active-phase selection matching generate_calphad_pretrain.py."""
    el_set = set(comps_no_va) | {"VA"}
    skip_words = (
        "GRAPHITE", "DIAMOND", "GAS", "HALITE", "SPINEL", "CORUND",
        "SIO2", "TIO2", "AL2O3", "Y2O3", "CHALC", "DISL", "PYRR",
    )
    priority, secondary = [], []
    for pname, pdef in db.phases.items():
        pu = pname.upper()
        if any(sw in pu for sw in skip_words):
            continue
        ok = True
        for subl in pdef.constituents:
            if not ({s.name for s in subl} & el_set):
                ok = False
                break
        if not ok:
            continue
        ch = classify_phase_channel(pname, metal_class, x_interstitial=0.0)
        if ch in (0, 1, 2, 3, 4, 5) or any(w in pu for w in (
            "SIGMA", "LAVES", "DELTA", "ETA", "MU_PHASE", "THETA", "S_PHASE", "Q_PHASE",
            "MG2SI", "LC14", "ZN2MG", "BETA_AL3MG2", "AL13FE4", "AL6MN", "AL2CU", "MG17AL12",
            "G_AL12MG17", "MGZN", "TI3AL", "TIAL", "AL3TI", "AL3ZR", "AL3SC",
        )):
            priority.append(pname)
        else:
            secondary.append(pname)
    chosen = priority[:max_phases]
    if len(chosen) < max_phases:
        chosen.extend(secondary[: max_phases - len(chosen)])
    return sorted(set(chosen))


def _interp_crossing(T_arr, y_arr, thresh, rising=True):
    for i in range(len(T_arr) - 1):
        y0, y1 = float(y_arr[i]), float(y_arr[i + 1])
        if not (math.isfinite(y0) and math.isfinite(y1)):
            continue
        if rising and y0 < thresh <= y1:
            frac = (thresh - y0) / max(y1 - y0, 1e-9)
            return float(T_arr[i] + frac * (T_arr[i + 1] - T_arr[i]))
        if (not rising) and y0 >= thresh > y1:
            frac = (y0 - thresh) / max(y0 - y1, 1e-9)
            return float(T_arr[i] + frac * (T_arr[i + 1] - T_arr[i]))
    return float("nan")


def extract_critical_physical(T_coord, pf, conv, mc):
    """
    Extract [T_solidus, T_liquidus, T_solvus, T_matrix, f_ppt_max] enforcing physical bounds:
    - T_solvus is strictly evaluated in the solid state (capped at T_solidus when precipitates
      persist to incipient melting, NEVER drifting into the mushy zone T_sol < T < T_liq!).
    - T_matrix is capped at T_solidus.
    """
    tc = T_coord[conv]
    pfc = pf[conv]
    if len(tc) < 3:
        return [float("nan"), float("nan"), float("nan"), float("nan"), 0.0]

    f_liq = pfc[:, 0]
    f_ppt = pfc[:, 4] + pfc[:, 5] + pfc[:, 6] + pfc[:, 7]
    t_sol = _interp_crossing(tc, f_liq, 0.01, rising=True)
    t_liq = _interp_crossing(tc, f_liq, 0.99, rising=True)
    if math.isfinite(t_sol) and math.isfinite(t_liq) and t_liq < t_sol:
        t_liq = t_sol

    # Solid-state precipitate solvus: evaluate strictly over solid points (f_liq < 0.01)
    solid_mask = f_liq < 0.01
    if solid_mask.sum() >= 2:
        t_solvus = _interp_crossing(tc[solid_mask], f_ppt[solid_mask], 0.005, rising=False)
        if not math.isfinite(t_solvus) and float(f_ppt[solid_mask][-1]) >= 0.005 and math.isfinite(t_sol):
            # Precipitate persists up to solidus melting -> solid-state solvus equals T_solidus
            t_solvus = float(t_sol)
    else:
        t_solvus = float("nan")
    if math.isfinite(t_solvus) and math.isfinite(t_sol) and t_solvus > t_sol:
        t_solvus = float(t_sol)

    if mc == "steel":
        t_mat = _interp_crossing(tc, pfc[:, 1], 0.50, rising=True)
    elif mc == "titanium":
        t_mat = _interp_crossing(tc, pfc[:, 2], 0.50, rising=True)
    else:
        t_mat = float("nan")
    if math.isfinite(t_mat) and math.isfinite(t_sol) and t_mat > t_sol:
        t_mat = float(t_sol)

    f_ppt_max = float(np.max(f_ppt[solid_mask])) if solid_mask.any() else 0.0
    return [t_sol, t_liq, t_solvus, t_mat, f_ppt_max]


def _extract_eq_grid(eq, x_dim_names, grids, mc):
    """Extract composition-aware 8-channel phase fractions & GM from PyCalphad eq xarray."""
    ph_arr = np.asarray(eq["Phase"].values)
    np_arr = np.asarray(eq["NP"].values)
    gm_arr = np.asarray(eq["GM"].values)
    x_arr = np.asarray(eq["X"].values)
    comp_coords = [str(c).upper() for c in eq["X"].coords["component"].values]
    int_comp_idxs = [ci for ci, cn in enumerate(comp_coords) if cn in INTERSTITIALS]

    dims = list(eq["Phase"].dims)
    ph_sq = np.squeeze(ph_arr, axis=(dims.index("N"), dims.index("P")))
    np_sq = np.squeeze(np_arr, axis=(dims.index("N"), dims.index("P")))
    rem_dims = [d for d in dims if d not in ("N", "P")]

    x_dims = list(eq["X"].dims)
    x_sq = np.squeeze(x_arr, axis=(x_dims.index("N"), x_dims.index("P")))
    x_rem_dims = [d for d in x_dims if d not in ("N", "P")]

    gm_dims_all = list(eq["GM"].dims)
    gm_sq = np.squeeze(gm_arr, axis=(gm_dims_all.index("N"), gm_dims_all.index("P")))
    gm_rem_dims = [d for d in gm_dims_all if d not in ("N", "P")]

    t_ax = rem_dims.index("T")
    v_ax = rem_dims.index("vertex")
    x_axes = [rem_dims.index(xd) for xd in x_dim_names]
    ph_ord = np.transpose(ph_sq, x_axes + [t_ax, v_ax])
    np_ord = np.transpose(np_sq, x_axes + [t_ax, v_ax])

    xt_ax = x_rem_dims.index("T")
    xv_ax = x_rem_dims.index("vertex")
    xc_ax = x_rem_dims.index("component")
    xx_axes = [x_rem_dims.index(xd) for xd in x_dim_names]
    x_ord = np.transpose(x_sq, xx_axes + [xt_ax, xv_ax, xc_ax])

    gt_ax = gm_rem_dims.index("T")
    gx_axes = [gm_rem_dims.index(xd) for xd in x_dim_names]
    gm_ord = np.transpose(gm_sq, gx_axes + [gt_ax])

    T_coord = np.asarray(eq.coords["T"].values, dtype=np.float32)
    shape_x = [len(arr) for _, arr in grids]

    out_map = {}
    n_reclassified_fcc = 0
    n_reclassified_hcp = 0

    for multi_i in np.ndindex(*shape_x):
        key = tuple(round(float(grids[d_i][1][multi_i[d_i]]), 5) for d_i in range(len(grids)))
        ph_slice = ph_ord[multi_i]
        np_slice = np_ord[multi_i]
        x_slice = x_ord[multi_i]  # (T, vertex, component)
        gm_slice = gm_ord[multi_i]

        pf = np.zeros((len(T_coord), 8), dtype=np.float32)
        conv = np.zeros(len(T_coord), dtype=bool)
        gm_kj = np.full(len(T_coord), np.nan, dtype=np.float32)

        for ti in range(len(T_coord)):
            tot_f = 0.0
            for vi in range(ph_slice.shape[1]):
                pn = str(ph_slice[ti, vi])
                fv = float(np_slice[ti, vi])
                if pn and pn != "" and math.isfinite(fv) and fv > 1e-5:
                    x_int = 0.0
                    for ci in int_comp_idxs:
                        xv = float(x_slice[ti, vi, ci])
                        if math.isfinite(xv) and xv > 0.0:
                            x_int += xv
                    ch_old = classify_phase_channel(pn, mc, x_interstitial=0.0)
                    ch_new = classify_phase_channel(pn, mc, x_interstitial=x_int)
                    if ch_old == CH_FCC and ch_new == CH_CARBIDE_NITRIDE:
                        n_reclassified_fcc += 1
                    elif ch_old == CH_HCP and ch_new == CH_CARBIDE_NITRIDE:
                        n_reclassified_hcp += 1
                    pf[ti, ch_new] += fv
                    tot_f += fv
            if tot_f > 0.90:
                pf[ti] /= tot_f
                conv[ti] = True
                gv = float(gm_slice[ti])
                if math.isfinite(gv):
                    gm_kj[ti] = gv / 1000.0
        out_map[key] = (pf, gm_kj, conv)
    return out_map, n_reclassified_fcc, n_reclassified_hcp


def run_subsystem_group(task):
    gid, tdb_name, mc, el_tuple, T_vals, items = task
    t0 = time.time()
    # items: list of (orig_idx, comp_at_upper_dict)
    db = _get_db(tdb_name)
    # Choose base element as element with largest mean fraction across items
    mean_f = {e: float(np.mean([c.get(e, 0.0) for _, c in items])) for e in el_tuple}
    base_el = max(mean_f.items(), key=lambda kv: kv[1])[0]
    sol_els = [e for e in el_tuple if e != base_el]
    comps_no_va = [base_el] + sol_els
    comps = comps_no_va + ["VA"]
    phases = _select_active_phases(db, comps_no_va, mc, max_phases=14)

    # Check if solute values form a clean compact Cartesian grid
    uniq_grids = [(e, sorted({round(float(c[e]), 5) for _, c in items})) for e in sol_els]
    grid_prod = 1
    for _, u in uniq_grids:
        grid_prod *= len(u)

    results = {}
    n_fcc_rc, n_hcp_rc = 0, 0
    mode = "grid"
    try:
        if grid_prod <= max(320, int(2.5 * len(items))):
            conds = {v.P: 101325.0, v.N: 1.0, v.T: [float(t) for t in T_vals]}
            for e, arr in uniq_grids:
                conds[v.X(e)] = arr
            eq = equilibrium(db, comps, phases, conds, calc_opts={"pdens": 350})
            out_map, n_fcc_rc, n_hcp_rc = _extract_eq_grid(eq, [f"X_{e}" for e, _ in uniq_grids], uniq_grids, mc)
            for orig_idx, c in items:
                key = tuple(round(float(c[e]), 5) for e in sol_els)
                if key in out_map:
                    pf, gm_kj, conv = out_map[key]
                    if int(conv.sum()) >= 8:
                        crit = extract_critical_physical(np.asarray(T_vals, dtype=np.float32), pf, conv, mc)
                        results[orig_idx] = (pf, gm_kj, conv, np.asarray(crit, dtype=np.float32))
        else:
            mode = "pointwise"
            for orig_idx, c in items:
                conds = {v.P: 101325.0, v.N: 1.0, v.T: [float(t) for t in T_vals]}
                g_one = [(e, [round(float(c[e]), 5)]) for e in sol_els]
                for e, arr in g_one:
                    conds[v.X(e)] = arr
                eq = equilibrium(db, comps, phases, conds, calc_opts={"pdens": 350})
                out_map, nf, nh = _extract_eq_grid(eq, [f"X_{e}" for e, _ in g_one], g_one, mc)
                n_fcc_rc += nf
                n_hcp_rc += nh
                key = tuple(round(float(c[e]), 5) for e in sol_els)
                pf, gm_kj, conv = out_map[key]
                if int(conv.sum()) >= 8:
                    crit = extract_critical_physical(np.asarray(T_vals, dtype=np.float32), pf, conv, mc)
                    results[orig_idx] = (pf, gm_kj, conv, np.asarray(crit, dtype=np.float32))
        return gid, results, n_fcc_rc, n_hcp_rc, f"ok({mode}) {len(results)}/{len(items)} in {time.time()-t0:.1f}s ({tdb_name}:{mc}:{'-'.join(el_tuple)})"
    except Exception as e:
        return gid, results, n_fcc_rc, n_hcp_rc, f"ERR({str(e)[:80]}) ({tdb_name}:{mc}:{'-'.join(el_tuple)})"


def main():
    verify_channel_mapping()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--in-dir", default=str(BASE_DIR / "data/calphad_pretrain"))
    ap.add_argument("--out-dir", default=str(BASE_DIR / "data/calphad_pretrain"))
    args = ap.parse_args()

    t0 = time.time()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metas = [json.loads(l) for l in open(in_dir / "calphad_pretrain_assessed_meta.jsonl", encoding="utf-8")]
    arr = np.load(in_dir / "calphad_pretrain_assessed_arrays.npz")
    T_K = arr["T_K"].copy()
    pf = arr["pf"].copy()
    gm = arr["gm"].copy()
    conv = arr["conv"].copy()
    crit = arr["crit"].copy()
    N = len(metas)

    # Pre-fix diagnostics
    steel_idx = [i for i, m in enumerate(metas) if m["metal_class"] == "steel"]
    pre_steel_hcp_gt1 = sum(1 for i in steel_idx if (pf[i, :, 3] > 0.01).any())
    pre_steel_carb_mean = float(pf[steel_idx, :, 5].mean())
    pre_solvus_gt_sol = int(np.sum(np.isfinite(crit[:, 0]) & np.isfinite(crit[:, 2]) & (crit[:, 2] > crit[:, 0] + 1e-3)))

    # Group ALL C/N/B-containing trajectories by (tdb, mc, elements, T_grid)
    groups = defaultdict(list)
    n_cnb = 0
    for i, m in enumerate(metas):
        comp_u = {k.upper(): float(val) for k, val in m["comp_at"].items() if float(val) > 1e-6}
        if any(e in INTERSTITIALS for e in comp_u):
            n_cnb += 1
            el_tuple = tuple(sorted(comp_u.keys()))
            t_key = tuple(round(float(t), 2) for t in T_K[i].tolist())
            groups[(m["tdb"], m["metal_class"], el_tuple, t_key)].append((i, comp_u))

    tasks = []
    gid = 0
    for (tdb_name, mc, el_tuple, t_key), items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        # If multiple original 6x6x6 grids share the same element set (e.g. Al-C-Fe-Mn n=432),
        # split into contiguous sub-grids of 216 (or chunks of 16 if still irregular) so 96 workers stay saturated!
        items_sorted = sorted(items, key=lambda x: x[0])
        sub_chunks = [items_sorted]
        if len(items_sorted) > 250:
            sub_chunks = [items_sorted[k : k + 216] for k in range(0, len(items_sorted), 216)]
        for ch_items in sub_chunks:
            mean_f = {e: float(np.mean([c.get(e, 0.0) for _, c in ch_items])) for e in el_tuple}
            base_el = max(mean_f.items(), key=lambda kv: kv[1])[0]
            sol_els = [e for e in el_tuple if e != base_el]
            gp = 1
            for e in sol_els:
                gp *= len({round(float(c[e]), 5) for _, c in ch_items})
            if gp <= max(320, int(2.5 * len(ch_items))):
                tasks.append((gid, tdb_name, mc, el_tuple, list(t_key), ch_items))
                gid += 1
            else:
                # Shard pointwise fallback cleanly across workers (16 alloys/worker)
                for k in range(0, len(ch_items), 16):
                    tasks.append((gid, tdb_name, mc, el_tuple, list(t_key), ch_items[k : k + 16]))
                    gid += 1

    print(f"[CALPHAD-V11] Total={N:,} | C/N/B trajectories to recompute={n_cnb:,} across {len(tasks)} subsystem groups | workers={args.workers}", flush=True)
    print(f"[Pre-fix] steel HCP>1%={pre_steel_hcp_gt1}/{len(steel_idx)}, steel mean carbide={pre_steel_carb_mean:.5f}, T_solvus>T_sol={pre_solvus_gt_sol}", flush=True)

    n_updated = 0
    tot_fcc_rc = 0
    tot_hcp_rc = 0
    errors = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
        futs = [ex.submit(run_subsystem_group, t) for t in tasks]
        for done_i, fut in enumerate(as_completed(futs), 1):
            gid, res_map, nf, nh, msg = fut.result()
            tot_fcc_rc += nf
            tot_hcp_rc += nh
            if msg.startswith("ERR"):
                errors.append(msg)
            for idx, (pf_i, gm_i, conv_i, crit_i) in res_map.items():
                pf[idx] = pf_i
                gm[idx] = gm_i
                conv[idx] = conv_i
                crit[idx] = crit_i
                n_updated += 1
            if done_i % 10 == 0 or done_i == len(tasks):
                print(f"  [{done_i:3d}/{len(tasks)} | {time.time()-t0:5.1f}s] updated={n_updated:,}/{n_cnb:,} | MC_rc={tot_fcc_rc:,} M2C_rc={tot_hcp_rc:,} | {msg}", flush=True)

    # Re-extract critical temperatures physically for ALL 42,653 trajectories (enforcing T_solvus <= T_solidus!)
    for i in range(N):
        crit[i] = extract_critical_physical(T_K[i], pf[i], conv[i], metas[i]["metal_class"])

    post_steel_hcp_gt1 = sum(1 for i in steel_idx if (pf[i, :, 3] > 0.01).any())
    post_steel_carb_mean = float(pf[steel_idx, :, 5].mean())
    post_solvus_gt_sol = int(np.sum(np.isfinite(crit[:, 0]) & np.isfinite(crit[:, 2]) & (crit[:, 2] > crit[:, 0] + 1e-3)))

    np.savez_compressed(
        out_dir / "calphad_assessed_trajectories_42653.npz",
        T_K=T_K.astype(np.float32),
        pf=pf.astype(np.float32),
        gm=gm.astype(np.float32),
        conv=conv.astype(np.bool_),
        crit=crit.astype(np.float32),
    )
    with open(out_dir / "calphad_assessed_trajectories_42653_meta.jsonl", "w", encoding="utf-8") as fw:
        for m in metas:
            fw.write(json.dumps(m) + "\n")

    # Update pre-featurized tensor bank directly from v7 bank (same compositions/order, updated pf/gm/conv/crit!)
    v7_bank_p = in_dir / "calphad_pretrain_assessed_bank.pt"
    if v7_bank_p.exists():
        bank = torch.load(v7_bank_p, map_location="cpu", weights_only=False)
        assert bank["pf"].shape[0] == N
        bank["pf"] = torch.from_numpy(pf.astype(np.float32))
        bank["gm"] = torch.from_numpy(gm.astype(np.float32))
        bank["conv"] = torch.from_numpy(conv.astype(np.bool_))
        bank["crit"] = torch.from_numpy(crit.astype(np.float32))
        torch.save(bank, out_dir / "calphad_assessed_trajectories_42653_bank.pt")
        print(f"[Saved] {out_dir / 'calphad_assessed_trajectories_42653_bank.pt'}", flush=True)

    audit = {
        "n_total": N,
        "n_cnb_targeted": n_cnb,
        "n_cnb_recomputed": n_updated,
        "n_subsystem_groups": len(tasks),
        "n_group_errors": len(errors),
        "errors": errors,
        "vertices_reclassified_FCC_to_MC_carbide": tot_fcc_rc,
        "vertices_reclassified_HCP_to_M2C_carbide": tot_hcp_rc,
        "steel_n_total": len(steel_idx),
        "steel_hcp_gt1pct_before": pre_steel_hcp_gt1,
        "steel_hcp_gt1pct_after": post_steel_hcp_gt1,
        "steel_mean_carbide_before": round(pre_steel_carb_mean, 5),
        "steel_mean_carbide_after": round(post_steel_carb_mean, 5),
        "T_solvus_gt_T_solidus_before": pre_solvus_gt_sol,
        "T_solvus_gt_T_solidus_after": post_solvus_gt_sol,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "carbide_resolution_summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("\n=== CALPHAD V11 RECOMPUTE COMPLETE ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
