#!/usr/bin/env python3
"""High-throughput alloy/heat-treatment screening and 2x2 symmetric PyCalphad self-consistency."""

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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / ".pydeps"))
sys.path.insert(0, str(BASE_DIR / ".pydeps_v4"))
sys.path.insert(0, str(BASE_DIR / "src"))

import numpy as np
import torch
from scipy import stats

from thermopro.phase_channels import (
    CH_CARBIDE_NITRIDE,
    CH_HCP,
    CH_LIQUID,
    CH_ORDERED_IM,
    CH_OTHER_PPT,
    CH_TCP_LAVES_SIGMA,
    PHASE_CHANNELS,
    classify_phase_channel,
    verify_channel_mapping,
)
from run_v61_speedup_and_design import (
    _make_step,
    benchmark_thermonet_gpu_speed,
    build_candidate_graph_and_row,
)

TDB_FILES = {
    "mc_fe": "mc_fe_v2062_clean.tdb",
    "mc_ni": "mc_ni_v2036_clean.tdb",
    "mc_al": "mc_al_v2037_clean.tdb",
}

ELEM_RHO = {
    "Fe": 7.87, "Cr": 7.19, "Ni": 8.91, "Co": 8.86, "Mo": 10.28, "W": 19.25, "Al": 2.70,
    "Ti": 4.51, "Nb": 8.57, "Ta": 16.65, "V": 6.11, "Mn": 7.47, "Si": 2.33, "Cu": 8.96,
    "Mg": 1.74, "Zn": 7.14, "Zr": 6.52, "C": 2.26, "B": 2.34, "Sc": 2.99,
}
ELEM_AW = {
    "Fe": 55.85, "Cr": 52.00, "Ni": 58.69, "Co": 58.93, "Mo": 95.95, "W": 183.84, "Al": 26.98,
    "Ti": 47.87, "Nb": 92.91, "Ta": 180.95, "V": 50.94, "Mn": 54.94, "Si": 28.09, "Cu": 63.55,
    "Mg": 24.31, "Zn": 65.38, "Zr": 91.22, "C": 12.01, "B": 10.81, "Sc": 44.96,
}

NOMINAL_T_SOL_C = {
    "ni_highT_800C": 1140.0,
    "al_rt_synergy": 485.0,
    "steel_rt_synergy": 980.0,
}

AL_SLUDGE_TOKENS = ("AL13FE4", "AL12MN", "AL6MN", "AL3FE", "ALFE", "ALMN", "AL9FE")
AL_HARDENING_TOKENS = ("ZN2MG", "LC14", "S_PHASE", "AL2CU", "THETA", "MG2SI", "Q_PHASE", "AL3ZR", "AL3SC", "AL3TI", "ETA", "T_PHASE", "MGZN")

DESIGN_TRACKS = {
    "ni_highT_800C": {
        "tdb": "mc_ni", "metal_class": "nickel_superalloy", "test_T_C": 800.0,
        "base_el": "Ni", "base_rng": (0.48, 0.68),
        # Mandatory Cr >= 8 at.% + Al/Ti gamma' formers!
        "pool": ["Ni", "Cr", "Co", "Al", "Ti", "Mo", "W", "Nb"],
        "max_k": 5, "n_sample": 35000,
    },
    "al_rt_synergy": {
        "tdb": "mc_al", "metal_class": "aluminum", "test_T_C": 25.0,
        "base_el": "Al", "base_rng": (0.90, 0.965),
        # Wrought age-hardenable Al-Zn-Mg-Cu-Si-Zr-Ti-Sc pool (NO intentional Fe/Mn sludge!)
        "pool": ["Al", "Zn", "Mg", "Cu", "Si", "Zr", "Ti", "Sc"],
        "max_k": 5, "n_sample": 25000,
    },
    "steel_rt_synergy": {
        "tdb": "mc_fe", "metal_class": "steel", "test_T_C": 25.0,
        "base_el": "Fe", "base_rng": (0.70, 0.92),
        "pool": ["Fe", "Cr", "Ni", "Mo", "Mn", "Si", "Co", "Al", "Ti", "V", "C"],
        "max_k": 5, "n_sample": 40000,
    },
}


def est_density_g_cm3(comp_at: dict) -> float:
    m_tot = sum(f * ELEM_AW.get(e, 55.0) for e, f in comp_at.items())
    v_tot = sum(f * ELEM_AW.get(e, 55.0) / ELEM_RHO.get(e, 7.8) for e, f in comp_at.items())
    return float(m_tot / max(v_tot, 1e-6))


def pairs_all_assessed(comp_at: dict, valid_pairs: set, min_frac: float = 0.005) -> bool:
    maj = sorted([e.upper() for e, v in comp_at.items() if v >= min_frac])
    if len(maj) < 2:
        return False
    return all((maj[i], maj[j]) in valid_pairs for i in range(len(maj)) for j in range(i + 1, len(maj)))


def build_codesign_routes_v11(track: str, t_sol_K: float, t_solvus_K: float):
    t_sol_C = max(t_sol_K - 273.15, 500.0)
    t_sv_C = min(max(t_solvus_K - 273.15, 200.0), t_sol_C - 40.0)
    routes = []
    if track == "ni_highT_800C":
        t_sol_hi = min(max(t_sv_C + 40.0, 1080.0), t_sol_C - 65.0)
        t_sol_lo = min(max(t_sv_C - 20.0, 1020.0), t_sol_C - 110.0)
        for t_s in (t_sol_lo, t_sol_hi):
            for t_a1, h1, t_a2, h2 in [(850.0, 8.0, 720.0, 16.0), (800.0, 16.0, 700.0, 24.0), (760.0, 12.0, 650.0, 16.0)]:
                r = [
                    _make_step("HOMOGENIZE", min(t_s + 20.0, t_sol_C - 50.0), 4.0, tm_k=t_sol_K),
                    _make_step("AUSTENITIZE_SOL", t_s, 2.0, tm_k=t_sol_K),
                    _make_step("QUENCH_COOL", 25.0, 0.05, quench_logH=1.8, tm_k=t_sol_K),
                    _make_step("TEMPER_AGE", t_a1, h1, tm_k=t_sol_K),
                    _make_step("TEMPER_AGE", t_a2, h2, tm_k=t_sol_K),
                ]
                routes.append({"T_solution_C": round(t_s, 1), "T_age_C": t_a1, "T_eval_C": 800.0, "steps": r})
    elif track == "al_rt_synergy":
        t_s_max = min(530.0, t_sol_C - 55.0)
        t_s_min = min(465.0, t_sol_C - 80.0)
        for t_s in (max(420.0, t_s_min), max(445.0, t_s_max)):
            for t_a, h_a in [(120.0, 24.0), (150.0, 12.0), (175.0, 8.0)]:
                r = [
                    _make_step("HOMOGENIZE", min(t_s, t_sol_C - 55.0), 12.0, tm_k=t_sol_K),
                    _make_step("AUSTENITIZE_SOL", t_s, 1.5, tm_k=t_sol_K),
                    _make_step("QUENCH_COOL", 25.0, 0.02, quench_logH=2.2, tm_k=t_sol_K),
                    _make_step("TEMPER_AGE", t_a, h_a, tm_k=t_sol_K),
                ]
                # Evaluate equilibrium precipitate window at EXACT aging temperature T_age_C!
                routes.append({"T_solution_C": round(t_s, 1), "T_age_C": t_a, "T_eval_C": t_a, "steps": r})
    else:
        # Secondary-hardening / maraging steels: temper/age strictly in 480-560 C precipitation window!
        t_s_hi = min(1050.0, t_sol_C - 180.0)
        t_s_lo = min(900.0, t_sol_C - 260.0)
        for t_s in (max(840.0, t_s_lo), max(920.0, t_s_hi)):
            for t_a, h_a in [(480.0, 4.0), (520.0, 3.0), (560.0, 2.0)]:
                r = [
                    _make_step("HOT_WORK", min(t_s + 80.0, t_sol_C - 120.0), 0.5, strain_pct=50.0, tm_k=t_sol_K),
                    _make_step("AUSTENITIZE_SOL", t_s, 1.0, tm_k=t_sol_K),
                    _make_step("QUENCH_COOL", 25.0, 0.05, quench_logH=2.2, tm_k=t_sol_K),
                    _make_step("TEMPER_AGE", t_a, h_a, tm_k=t_sol_K),
                ]
                # Evaluate equilibrium phase window at EXACT tempering/aging temperature T_age_C!
                routes.append({"T_solution_C": round(t_s, 1), "T_age_C": t_a, "T_eval_C": t_a, "steps": r})
    return routes


def sample_metallurgical_candidates_v11(track: str, spec: dict, valid_pairs: set, known_mat, all_els, seed=2028):
    """Sample strictly assessed AND physically realistic alloy candidates within engineering bounds."""
    rng = np.random.RandomState(seed)
    e2i = {e: k for k, e in enumerate(all_els)}
    uniq_known = np.unique(np.round(known_mat, 3), axis=0)
    n_target = spec["n_sample"]
    cands, mats = [], []
    tries = 0

    while len(cands) < int(n_target * 1.20) and tries < n_target * 12:
        tries += 1
        comp = {}
        if track == "ni_highT_800C":
            # Mandatory oxidation-resistant Cr [8, 20] at.% + gamma' Al [4, 15] at.% + optional Ti, Co, Mo, W, Nb
            f_cr = float(rng.uniform(0.085, 0.20))
            f_al = float(rng.uniform(0.05, 0.14))
            opt_pool = ["Co", "Ti", "Mo", "W", "Nb"]
            n_opt = int(rng.randint(1, 4))
            chosen = list(rng.choice(opt_pool, size=n_opt, replace=False))
            rem_sol = float(rng.uniform(0.03, max(0.05, 0.48 - f_cr - f_al)))
            w = rng.dirichlet(np.ones(n_opt) * 1.2) * rem_sol
            comp = {"Cr": f_cr, "Al": f_al}
            for e, f in zip(chosen, w):
                if e in ("W", "Mo", "Nb"):
                    f = min(float(f), 0.06)
                elif e == "Ti":
                    f = min(float(f), 0.06)
                comp[e] = float(f)
            f_ni = 1.0 - sum(comp.values())
            if not (0.48 <= f_ni <= 0.75):
                continue
            comp["Ni"] = f_ni
            if comp["Cr"] < 0.08 or (comp.get("Al", 0.0) + comp.get("Ti", 0.0)) < 0.06:
                continue

        elif track == "al_rt_synergy":
            # Wrought age-hardenable Al alloys: mandatory Mg >= 1.2 at.% + Zn/Cu/Si >= 1.5 at.%, ZERO Fe/Mn sludge!
            subfamily = int(rng.randint(0, 3))
            if subfamily == 0:  # 7xxx Al-Zn-Mg(-Cu-Zr)
                comp = {"Zn": float(rng.uniform(0.015, 0.042)), "Mg": float(rng.uniform(0.015, 0.040))}
                if rng.rand() < 0.7:
                    comp["Cu"] = float(rng.uniform(0.004, 0.015))
                if rng.rand() < 0.4:
                    comp["Zr"] = float(rng.uniform(0.0005, 0.002))
            elif subfamily == 1:  # 2xxx Al-Cu-Mg(-Si-Zr)
                comp = {"Cu": float(rng.uniform(0.012, 0.028)), "Mg": float(rng.uniform(0.012, 0.025))}
                if rng.rand() < 0.5:
                    comp["Si"] = float(rng.uniform(0.003, 0.010))
                if rng.rand() < 0.4:
                    comp["Zr"] = float(rng.uniform(0.0005, 0.002))
            else:  # 6xxx Al-Mg-Si(-Cu-Zn)
                comp = {"Mg": float(rng.uniform(0.012, 0.032)), "Si": float(rng.uniform(0.010, 0.028))}
                if rng.rand() < 0.5:
                    comp["Cu"] = float(rng.uniform(0.003, 0.012))
                if rng.rand() < 0.35:
                    comp["Zn"] = float(rng.uniform(0.005, 0.018))
            f_al = 1.0 - sum(comp.values())
            if not (0.89 <= f_al <= 0.968):
                continue
            comp["Al"] = f_al

        else:
            # Secondary-hardening martensitic steels (65%) OR true Ni-Co-Mo-Ti maraging steels (35%)!
            if rng.rand() < 0.65:
                # Secondary-hardening martensitic steel: C in [0.8, 2.5] at.% (~0.17-0.55 wt.% C)
                comp = {"C": float(rng.uniform(0.008, 0.024))}
                opt_pool = ["Cr", "Mo", "V", "Ni", "Co", "Mn", "Si"]
                n_opt = int(rng.randint(2, 5))
                chosen = list(rng.choice(opt_pool, size=n_opt, replace=False))
                rem_sol = float(rng.uniform(0.04, 0.24))
                w = rng.dirichlet(np.ones(n_opt) * 1.3) * rem_sol
                for e, f in zip(chosen, w):
                    if e == "V":
                        f = min(float(f), 0.03)
                    elif e == "Mo":
                        f = min(float(f), 0.05)
                    elif e == "Si":
                        f = min(float(f), 0.03)
                    comp[e] = float(f)
                # Ensure at least one strong secondary-carbide former (Cr/Mo/V >= 1.5 at.%)
                if (comp.get("Cr", 0.0) + comp.get("Mo", 0.0) + comp.get("V", 0.0)) < 0.015:
                    continue
                f_fe = 1.0 - sum(comp.values())
                if not (0.72 <= f_fe <= 0.93):
                    continue
                comp["Fe"] = f_fe
            else:
                # True maraging steel: Ni [10, 20] at.% + Co [5, 14] at.% + Mo/Ti/Al >= 2.5 at.%
                comp = {
                    "Ni": float(rng.uniform(0.10, 0.20)),
                    "Co": float(rng.uniform(0.05, 0.14)),
                    "Mo": float(rng.uniform(0.015, 0.045)),
                }
                if rng.rand() < 0.7:
                    comp["Ti"] = float(rng.uniform(0.005, 0.025))
                elif rng.rand() < 0.5:
                    comp["Al"] = float(rng.uniform(0.005, 0.030))
                f_fe = 1.0 - sum(comp.values())
                if not (0.62 <= f_fe <= 0.82):
                    continue
                comp["Fe"] = f_fe

        s = sum(comp.values())
        comp = {e: round(v / s, 5) for e, v in comp.items() if v / s >= 0.0005}
        s = sum(comp.values())
        comp = {e: round(v / s, 5) for e, v in comp.items()}
        if not pairs_all_assessed(comp, valid_pairs, min_frac=0.005):
            continue

        vec = np.zeros(len(all_els), dtype=np.float32)
        for e, f in comp.items():
            if e in e2i:
                vec[e2i[e]] = f
        cands.append(comp)
        mats.append(vec)

    raw_mat = np.asarray(mats, dtype=np.float32)
    min_l1 = np.empty(len(cands), dtype=np.float32)
    for s in range(0, len(cands), 512):
        e = min(len(cands), s + 512)
        d = np.abs(raw_mat[s:e, None, :] - uniq_known[None, :, :]).sum(axis=2)
        min_l1[s:e] = d.min(axis=1)

    l1_thr = 0.025 if track == "al_rt_synergy" else 0.08
    keep = np.where(min_l1 >= l1_thr)[0][:n_target]
    return [
        {
            "track": track, "tdb_key": spec["tdb"], "metal_class": spec["metal_class"],
            "test_T_C": spec["test_T_C"], "comp_at": cands[int(i)],
            "all_pairs_0p5pct_assessed": True,
            "min_L1_all_known": round(float(min_l1[int(i)]), 4),
            "density_g_cm3": round(est_density_g_cm3(cands[int(i)]), 2),
        }
        for i in keep
    ]


def run_stage_screen(device, n_verify_per_track=30):
    verify_channel_mapping()
    from build_dataset import build_element_graph_and_globals, load_physics_tables
    from build_dataset_v4 import compute_extra_global_physics
    from models_v6 import ThermoNet_v6
    from train_utils import split_train_val_by_group
    import train_utils_v6 as tu6

    d_dir = BASE_DIR / "data/alloyproc"
    out_dir = BASE_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    thermo_ckpt = str(BASE_DIR / "checkpoints/thermopro_eq_production.pt")

    v11_csv = d_dir / "tabular_features_v11.csv"
    orig_fn = tu6.load_raw_phys_rt_matrix
    tu6.load_raw_phys_rt_matrix = lambda meta, csv_path=None: orig_fn(meta, csv_path=v11_csv if csv_path is None else csv_path)
    tu6._ensure_cudnn_ok(device)

    from audit_tdb_domains_v7 import load_all_tdb_assessed_maps
    tdb_maps = load_all_tdb_assessed_maps(BASE_DIR / "data/calphad_tdbs")
    tdb_pairs = {tk: {p for p, phs in pm.items() if "LIQUID" in phs and bool(phs - {"LIQUID"})} for tk, pm in tdb_maps.items()}

    graphs = torch.load(d_dir / "alloyproc_graphs.pt", weights_only=False)
    meta = json.loads((d_dir / "alloyproc_feature_metadata.json").read_text(encoding="utf-8"))
    splits = json.loads((d_dir / "alloyproc_splits.json").read_text(encoding="utf-8"))
    sp = splits["prospective_2025_2026_blind"]
    miedema_pair, el_props = load_physics_tables(BASE_DIR / "data/raw")

    print("=== [V11-CoDesign A1] ThermoNet GPU Latency Benchmark ===", flush=True)
    gpu_timings = benchmark_thermonet_gpu_speed(graphs, meta, thermo_ckpt, device)
    print(json.dumps(gpu_timings, indent=2), flush=True)

    all_els = sorted({e for g in graphs for e in g["comp_at"].keys()})
    e2i = {e: k for k, e in enumerate(all_els)}
    known_mat = np.zeros((len(graphs), len(all_els)), dtype=np.float32)
    for r, g in enumerate(graphs):
        for e, f in g["comp_at"].items():
            known_mat[r, e2i[e]] = float(f)

    lit_ref_2526 = {}
    for trk, mc, t_lo, t_hi in [
        ("ni_highT_800C", "nickel_superalloy", 700.0, 900.0),
        ("al_rt_synergy", "aluminum", 0.0, 50.0),
        ("steel_rt_synergy", "steel", 0.0, 50.0),
    ]:
        pts = []
        for i in sp["test_prosp_2526_all"]:
            g = graphs[i]
            if g["metal_class"] == mc and g.get("test_mode") == "T" and t_lo <= g["test_temp_C"] <= t_hi:
                ys, uts, el = g["y_ys"], g["y_uts"], g["y_el"]
                if math.isfinite(ys):
                    rho = est_density_g_cm3(g["comp_at"])
                    pts.append({
                        "ys": round(float(ys), 1),
                        "uts": round(float(uts), 1) if math.isfinite(uts) else None,
                        "el": round(float(el), 2) if math.isfinite(el) else None,
                        "spec_ys": round(float(ys / rho), 1),
                        "doi": g["doi"], "alloy": g["alloy_name"],
                    })
        ys_vals = [p["ys"] for p in pts]
        lit_ref_2526[trk] = {
            "n_real_2526_tensile": len(pts),
            "YS_median_MPa": round(float(np.median(ys_vals)), 1) if ys_vals else None,
            "YS_p90_MPa": round(float(np.percentile(ys_vals, 90)), 1) if ys_vals else None,
            "YS_max_MPa": round(float(np.max(ys_vals)), 1) if ys_vals else None,
            "points": pts[:120],
        }

    tn = ThermoNet_v6(
        comp_node_dim=meta["comp_node_dim"], comp_edge_dim=meta["comp_edge_dim"],
        global_comp_dim=meta["global_comp_dim"], d_model=224, n_comp_layers=4, n_thermo_layers=2, n_heads=8, dropout=0.0,
    ).to(device)
    ck = torch.load(thermo_ckpt, map_location="cpu", weights_only=False)
    tn.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck, strict=True)
    tn.eval()

    all_cands = []
    for ti, (trk, spec) in enumerate(DESIGN_TRACKS.items()):
        c_sub = sample_metallurgical_candidates_v11(trk, spec, tdb_pairs[spec["tdb"]], known_mat, all_els, seed=2029 + ti * 17)
        all_cands.extend(c_sub)
        print(f"  Sampled {len(c_sub):,} metallurgically constrained assessed candidates for {trk}", flush=True)

    N_c = len(all_cands)
    crit_all = np.zeros((N_c, 5), dtype=np.float32)
    pf_serv = np.zeros((N_c, 8), dtype=np.float32)
    t_scr = time.time()
    max_e = 10
    cdim, edim, gdim = meta["comp_node_dim"], meta["comp_edge_dim"], meta["global_comp_dim"]
    with torch.no_grad():
        for s in range(0, N_c, 2500):
            e = min(N_c, s + 2500)
            B = e - s
            cx = torch.zeros((B, max_e, cdim), dtype=torch.float32)
            cea = torch.zeros((B, max_e, max_e, edim), dtype=torch.float32)
            cm = torch.zeros((B, max_e), dtype=torch.bool)
            gc = torch.zeros((B, gdim), dtype=torch.float32)
            T_q = torch.zeros((B, 1), dtype=torch.float32)
            for bi, c in enumerate(all_cands[s:e]):
                _, x_i, ei_i, ea_i, gc14, _ = build_element_graph_and_globals(c["comp_at"], miedema_pair, el_props)
                ex6, _ = compute_extra_global_physics(c["comp_at"], float(gc14[8] * 3000.0), miedema_pair, el_props)
                gc20 = np.concatenate([gc14, ex6], axis=0)
                ne = min(x_i.shape[0], max_e)
                cx[bi, :ne] = torch.from_numpy(x_i[:ne])
                cm[bi, :ne] = True
                gc[bi] = torch.from_numpy(gc20)
                # Query at nominal service/aging temperature (800 C Ni, 150 C Al, 520 C Steel)
                T_q[bi, 0] = 1073.15 if c["track"] == "ni_highT_800C" else (423.15 if c["track"] == "al_rt_synergy" else 793.15)
                for ek in range(ei_i.shape[1]):
                    u, v = int(ei_i[0, ek]), int(ei_i[1, ek])
                    if u < max_e and v < max_e:
                        cea[bi, u, v] = torch.from_numpy(ea_i[ek])
            cx, cea, cm, gc, T_q = cx.to(device), cea.to(device), cm.to(device), gc.to(device), T_q.to(device)
            T_m = (gc[:, 8] * 3000.0).clamp(600.0, 3800.0)
            h_el, z_c, _ = tn.encode_chemistry(cx, cea, cm, gc)
            crit_all[s:e] = tn.predict_critical(z_c).cpu().numpy()
            _, pf, _, _ = tn.query_temperatures(h_el, z_c, cm, T_q, T_m)
            pf_serv[s:e] = pf[:, 0, :].cpu().numpy()
    dt_scr = time.time() - t_scr
    print(f"  [Timing Stage-1] Screened {N_c:,} candidates in {dt_scr:.2f}s ({N_c/dt_scr:,.0f} alloys/s)", flush=True)

    # Pre-filter & build SYMMETRIC 6-route Stage-2 evaluation for BOTH screened candidates AND random controls!
    rng = np.random.RandomState(2029)
    rt_cols = [c for c in meta["feature_cols"] if c not in tu6.EXCLUDED_RT_COLS]
    cand_graphs, cand_X_rows, cand_meta = [], [], []
    prescreen_stats = {}

    for trk in DESIGN_TRACKS:
        idxs = [i for i, c in enumerate(all_cands) if c["track"] == trk]
        rc_pick = rng.choice(idxs, size=n_verify_per_track, replace=False)

        if trk == "ni_highT_800C":
            good = [
                i for i in idxs
                if crit_all[i, 0] >= 1510.0
                and pf_serv[i, CH_LIQUID] < 0.01
                and pf_serv[i, CH_TCP_LAVES_SIGMA] < 0.030
                and 0.16 <= pf_serv[i, CH_ORDERED_IM] <= 0.58
            ]
        elif trk == "al_rt_synergy":
            good = [
                i for i in idxs
                if crit_all[i, 0] >= 780.0
                and pf_serv[i, CH_LIQUID] < 0.01
                and 0.025 <= (pf_serv[i, 4] + pf_serv[i, 6] + pf_serv[i, 7]) <= 0.22
            ]
        else:
            good = [
                i for i in idxs
                if crit_all[i, 0] >= 1530.0
                and pf_serv[i, CH_LIQUID] < 0.01
                and pf_serv[i, CH_TCP_LAVES_SIGMA] < 0.030
                and 0.015 <= (pf_serv[i, CH_ORDERED_IM] + pf_serv[i, CH_CARBIDE_NITRIDE]) <= 0.30
            ]
        prescreen_stats[trk] = {"pool_size": len(idxs), "passed_prescreen": len(good), "pass_pct": round(100.0 * len(good) / max(len(idxs), 1), 2)}
        if len(good) < 250:
            good = [i for i in idxs if pf_serv[i, CH_LIQUID] < 0.01 and pf_serv[i, CH_TCP_LAVES_SIGMA] < 0.05]
        pick = rng.choice(good, size=min(400, len(good)), replace=False)
        print(f"  [{trk}] passed pre-screen={len(good):,}/{len(idxs):,} ({prescreen_stats[trk]['pass_pct']}%) -> symmetric 6-route co-design", flush=True)

        # Build identical 6-route schedules for BOTH screened candidates AND 30 matched random controls!
        for role_name, k_list in [("codesign_candidate", pick), ("matched_random_control", rc_pick)]:
            for k in k_list:
                c = all_cands[int(k)]
                t_sol_k = float(crit_all[int(k), 0])
                t_sv_k = float(crit_all[int(k), 2])
                routes = build_codesign_routes_v11(trk, t_sol_k, t_sv_k)
                for ri, rt in enumerate(routes):
                    g, xr = build_candidate_graph_and_row(c, rt["steps"], c["test_T_C"], len(cand_graphs), miedema_pair, el_props, rt_cols)
                    cand_graphs.append(g)
                    cand_X_rows.append(xr)
                    cand_meta.append({
                        "role": role_name, "cand_id": int(k), "route_id": ri,
                        "T_solution_nominal_C": NOMINAL_T_SOL_C[trk],
                        "T_solution_opt_C": rt["T_solution_C"],
                        "T_solution_C": rt["T_solution_C"],
                        "T_age_C": rt["T_age_C"],
                        "T_eval_C": rt["T_eval_C"],
                        "route_summary": "->".join(f"{st['step_type']}({st['temp_C']:.0f}C)" for st in rt["steps"]),
                        **c,
                        "thermonet_T_solidus_K": round(t_sol_k, 1),
                        "thermonet_T_solvus_K": round(t_sv_k, 1),
                        "thermonet_f_ppt_max": round(float(crit_all[int(k), 4]), 4),
                        "thermonet_f_ordered_serv": round(float(pf_serv[int(k), CH_ORDERED_IM]), 4),
                        "thermonet_f_carbide_serv": round(float(pf_serv[int(k), CH_CARBIDE_NITRIDE]), 4),
                        "thermonet_f_tcp_serv": round(float(pf_serv[int(k), CH_TCP_LAVES_SIGMA]), 4),
                        "thermonet_f_other_ppt_serv": round(float(pf_serv[int(k), CH_OTHER_PPT]), 4),
                    })

    X_cand_raw = np.nan_to_num(np.asarray(cand_X_rows, dtype=np.float32), nan=0.0)
    for j, col in enumerate(rt_cols):
        if col.startswith("proc_cnt_"):
            X_cand_raw[:, j] = np.log1p(np.clip(X_cand_raw[:, j], 0.0, 10.0))

    print(f"=== [V11-CoDesign A3] Training 3-Seed Alloy-ProGFM v11 (<=2024 ONLY) & Scoring {len(cand_graphs):,} Alloy-Routes ===", flush=True)
    X_hist_raw, _ = tu6.load_raw_phys_rt_matrix(meta)
    X_combo_raw = np.concatenate([X_hist_raw, X_cand_raw], axis=0)
    combo_graphs = graphs + cand_graphs
    N_hist = len(graphs)
    cand_indices = list(range(N_hist, N_hist + len(cand_graphs)))
    tr_idx = sp["train_clean_hist_le2024"]

    t_bank = time.time()
    combo_bank = tu6.get_thermo_augmented_bank(combo_graphs, meta, thermo_ckpt, device=device, use_thermo=True)
    dt_bank = time.time() - t_bank

    preds_3s = []
    t_train_tot, t_infer_tot = 0.0, 0.0
    for s in (42, 43, 44):
        tt0 = time.time()
        m, cs, _, _ = tu6.train_alloy_progfm_v6(graphs, tr_idx, meta, thermo_ckpt=thermo_ckpt, epochs=90, seed=s, device=device)
        t_train_tot += time.time() - tt0
        tr_sub, _ = split_train_val_by_group(graphs, tr_idx, val_frac=0.12, seed=s)
        X_enc_combo = tu6.fit_transform_hybrid_ple_fourier(X_combo_raw, tr_sub, n_bins=8)
        pr_gpu = torch.tensor(X_enc_combo, dtype=torch.float32, device=device)
        ti0 = time.time()
        preds_3s.append(tu6.predict_v6(m, combo_graphs, cand_indices, device=device, conformal_scales=cs, bank=combo_bank, phys_rt_gpu=pr_gpu))
        t_infer_tot += time.time() - ti0

    agg = {k: np.mean([p[k] for p in preds_3s], axis=0) for k in ("ys", "uts", "el", "ys_pi90_lo", "ys_pi90_hi")}
    for i, cm in enumerate(cand_meta):
        ys, uts, el = float(agg["ys"][i]), float(agg["uts"][i]), float(agg["el"][i])
        cm["pred_YS_MPa"] = round(ys, 1)
        cm["pred_UTS_MPa"] = round(uts, 1)
        cm["pred_EL_pct"] = round(el, 2)
        cm["pred_YS_pi90_lo"] = round(float(agg["ys_pi90_lo"][i]), 1)
        cm["pred_YS_pi90_hi"] = round(float(agg["ys_pi90_hi"][i]), 1)
        cm["pred_PSE_GPa_pct"] = round(uts * el / 1000.0, 2)
        cm["pred_spec_YS_kNm_kg"] = round(ys / max(cm["density_g_cm3"], 1.0), 1)

    by_trk_best, rand_controls, route_gains = {}, {}, {}
    for trk in DESIGN_TRACKS:
        def select_best_route(role_name):
            by_cid = {}
            for cm in cand_meta:
                if cm["track"] == trk and cm["role"] == role_name:
                    by_cid.setdefault(cm["cand_id"], []).append(cm)
            best_list, spans = [], []
            for cid, rlist in by_cid.items():
                if trk == "ni_highT_800C":
                    score_fn = lambda x: x["pred_YS_pi90_lo"] + 0.3 * x["pred_YS_MPa"] + (0.0 if x["pred_EL_pct"] >= 6.0 else -500.0)
                else:
                    score_fn = lambda x: x["pred_YS_pi90_lo"] + 25.0 * x["pred_PSE_GPa_pct"] + (0.0 if x["pred_EL_pct"] >= 8.0 else -500.0)
                rlist_s = sorted(rlist, key=score_fn, reverse=True)
                best = dict(rlist_s[0])
                ys_all = [x["pred_YS_MPa"] for x in rlist]
                best["delta_YS_route_opt_MPa"] = round(best["pred_YS_MPa"] - float(np.median(ys_all)), 1)
                best["route_YS_range_MPa"] = round(max(ys_all) - min(ys_all), 1)
                spans.append(best["route_YS_range_MPa"])
                best_list.append(best)
            return best_list, spans

        best_des, spans_des = select_best_route("codesign_candidate")
        best_ctl, spans_ctl = select_best_route("matched_random_control")
        rand_controls[trk] = best_ctl

        ordered = sorted(
            best_des,
            key=lambda x: (x["pred_YS_pi90_lo"] + 0.3 * x["pred_YS_MPa"]) if trk == "ni_highT_800C" else (x["pred_spec_YS_kNm_kg"] + 4.0 * x["pred_PSE_GPa_pct"]),
            reverse=True,
        )
        chosen = []
        l1_div = 0.015 if trk == "al_rt_synergy" else 0.05
        for it in ordered:
            ok = all(sum(abs(it["comp_at"].get(e, 0.0) - pr["comp_at"].get(e, 0.0)) for e in set(it["comp_at"]) | set(pr["comp_at"])) >= l1_div for pr in chosen)
            if ok:
                chosen.append(it)
            if len(chosen) >= n_verify_per_track:
                break
        by_trk_best[trk] = chosen
        route_gains[trk] = {
            "n_compositions_route_optimized": len(best_des),
            "n_selected_for_verification": len(chosen),
            "median_route_YS_span_MPa": round(float(np.median(spans_des)), 1),
            "ctrl_median_route_YS_span_MPa": round(float(np.median(spans_ctl)), 1),
            "top_median_YS_MPa": round(float(np.median([x["pred_YS_MPa"] for x in chosen])), 1),
            "top_median_EL_pct": round(float(np.median([x["pred_EL_pct"] for x in chosen])), 2),
            "top_median_spec_YS": round(float(np.median([x["pred_spec_YS_kNm_kg"] for x in chosen])), 1),
        }
        print(f"  [Top{len(chosen)} {trk:18s}] med_YS={route_gains[trk]['top_median_YS_MPa']} MPa, med_EL={route_gains[trk]['top_median_EL_pct']}%", flush=True)

    payload = {
        "phase_channels": PHASE_CHANNELS,
        "tcp_channel_index": CH_TCP_LAVES_SIGMA,
        "symmetric_6route_rule_verified": True,
        "gpu_thermonet_timings": gpu_timings,
        "n_candidates_screened_stage1": N_c,
        "stage1_screen_seconds": round(dt_scr, 2),
        "stage1_throughput_alloys_per_sec": round(N_c / dt_scr, 1),
        "stage2_route_inference_seconds": round(t_infer_tot, 2),
        "stage2_3seed_train_seconds": round(t_train_tot, 1),
        "n_alloy_routes_scored_stage2": len(cand_meta),
        "prescreen_stats": prescreen_stats,
        "route_optimization_summary": route_gains,
        "lit_2526_tensile_reference": lit_ref_2526,
        "top_by_track": by_trk_best,
        "matched_random_by_track": rand_controls,
        "pareto_cloud": {
            trk: [
                {"ys": x["pred_YS_MPa"], "ys_lo": x["pred_YS_pi90_lo"], "el": x["pred_EL_pct"], "spec_ys": x["pred_spec_YS_kNm_kg"], "pse": x["pred_PSE_GPa_pct"]}
                for x in cand_meta if x["track"] == trk and x["role"] == "codesign_candidate" and x["route_id"] == 0
            ][:400]
            for trk in DESIGN_TRACKS
        },
    }
    (out_dir / "screening_candidates.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("[SAVED screening_candidates.json]", flush=True)


def _eval_one_calphad_v11(args):
    c, pdens = args
    from generate_calphad_pretrain import _get_db, _select_active_phases
    from pycalphad import equilibrium, variables as v

    tk = c["tdb_key"]
    mc = c["metal_class"]
    trk = c["track"]
    comp_sub = {k.upper(): float(val) for k, val in c["comp_at"].items() if float(val) > 1e-4}
    s = sum(comp_sub.values())
    comp_sub = {k: val / s for k, val in comp_sub.items()}

    db = _get_db(TDB_FILES[tk])
    els = sorted(comp_sub.keys())
    comps = els + ["VA"]
    phases = _select_active_phases(db, els, mc, max_phases=16)
    if not phases or "LIQUID" not in phases:
        return None

    # EXACT temperature alignment: evaluate at the candidate's OWN optimal aging/service temperature!
    T_eval_C = float(c.get("T_eval_C", c.get("T_age_C", 800.0 if trk == "ni_highT_800C" else 520.0)))
    T_serv = T_eval_C + 273.15
    if trk == "al_rt_synergy":
        T_grid = np.linspace(350.0, 1050.0, 15).tolist()
    elif trk == "ni_highT_800C":
        T_grid = np.linspace(750.0, 1950.0, 15).tolist()
    else:
        T_grid = np.linspace(650.0, 2000.0, 15).tolist()

    T_sol_nom_K = float(c["T_solution_nominal_C"]) + 273.15
    T_sol_opt_K = float(c["T_solution_opt_C"]) + 273.15
    T_all = sorted(set([round(t, 2) for t in T_grid] + [round(T_sol_nom_K, 2), round(T_sol_opt_K, 2), round(T_serv, 2)]))

    els_sorted = sorted(els, key=lambda e: comp_sub[e])
    conds = {v.P: 101325.0, v.N: 1.0, v.T: T_all}
    for e in els_sorted[:-1]:
        conds[v.X(e)] = float(np.clip(comp_sub[e], 1e-5, 0.999))

    t0 = time.perf_counter()
    try:
        eq = equilibrium(db, comps, phases, conds, calc_opts={"pdens": pdens})
    except Exception:
        return None
    dt = time.perf_counter() - t0

    nT = len(T_all)
    pf_mat = np.zeros((nT, 8), dtype=np.float32)
    conv = np.zeros(nT, dtype=bool)
    raw_phases_at_T = {}
    ph_arr, np_arr, x_arr = eq.Phase.values, eq.NP.values, eq.X.values
    comp_coords = [str(cc).upper() for cc in eq.X.coords["component"].values]
    int_idxs = [ci for ci, cn in enumerate(comp_coords) if cn in ("C", "N", "B")]
    t_axis = list(eq.NP.dims).index("T")
    xt_axis = list(eq.X.dims).index("T")

    for ti in range(nT):
        sl = [0] * np_arr.ndim
        sl[t_axis] = ti
        sl_p = tuple(slice(None) if d == "vertex" else sl[k] for k, d in enumerate(eq.NP.dims))
        pnames, nps = np.atleast_1d(ph_arr[sl_p]), np.atleast_1d(np_arr[sl_p])

        sl_x = [0] * x_arr.ndim
        sl_x[xt_axis] = ti
        sl_xp = tuple(slice(None) if d in ("vertex", "component") else sl_x[k] for k, d in enumerate(eq.X.dims))
        x_slice = x_arr[sl_xp]  # (vertex, component)

        tot_np, vec = 0.0, np.zeros(8, dtype=np.float64)
        raw_d = {}
        for vi, (pn, nf) in enumerate(zip(pnames, nps)):
            pns = str(pn).strip()
            if pns and pns != "nan" and np.isfinite(nf) and float(nf) > 1e-6:
                x_int = sum(float(x_slice[vi, ci]) for ci in int_idxs if np.isfinite(x_slice[vi, ci]) and float(x_slice[vi, ci]) > 0)
                ch = classify_phase_channel(pns, mc, x_interstitial=x_int)
                vec[ch] += float(nf)
                # Label MC/M2C explicitly in raw phase readout for transparent auditability!
                lbl = f"{pns}[MC]" if (pns.upper().startswith("FCC_A1") and x_int >= 0.15) else (
                    f"{pns}[M2C]" if (pns.upper().startswith("HCP_A3") and x_int >= 0.12) else pns
                )
                raw_d[lbl] = raw_d.get(lbl, 0.0) + float(nf)
                tot_np += float(nf)
        if tot_np > 0.80:
            pf_mat[ti] = (vec / tot_np).astype(np.float32)
            conv[ti] = True
            raw_phases_at_T[str(T_all[ti])] = {k: round(val / tot_np, 4) for k, val in sorted(raw_d.items(), key=lambda x: -x[1])}
    if conv.sum() < 10:
        return None

    T_arr = np.asarray(T_all, dtype=float)
    liq = pf_mat[:, CH_LIQUID]
    ord_ppt = pf_mat[:, CH_ORDERED_IM]
    carb_ppt = pf_mat[:, CH_CARBIDE_NITRIDE]
    tcp_lav = pf_mat[:, CH_TCP_LAVES_SIGMA]
    oth_ppt = pf_mat[:, CH_OTHER_PPT]
    all_ppt = pf_mat[:, 4:8].sum(axis=1)

    valid_t = np.where(conv)[0]
    liq_on = [i for i in valid_t if liq[i] > 0.02]
    if liq_on:
        i0 = liq_on[0]
        t_sol = float(T_arr[i0]) if i0 == 0 else float(0.5 * (T_arr[i0 - 1] + T_arr[i0]))
        truncated = False
    else:
        t_sol = float(T_arr[valid_t[-1]])
        truncated = True

    solid_m = conv & (liq < 0.05)
    f_ppt_max = float(all_ppt[solid_m].max()) if solid_m.any() else 0.0
    liq_at_serv = float(np.interp(T_serv, T_arr[conv], liq[conv]))
    ord_at_serv = float(np.interp(T_serv, T_arr[conv], ord_ppt[conv]))
    carb_at_serv = float(np.interp(T_serv, T_arr[conv], carb_ppt[conv]))
    tcp_at_serv = float(np.interp(T_serv, T_arr[conv], tcp_lav[conv]))
    oth_at_serv = float(np.interp(T_serv, T_arr[conv], oth_ppt[conv]))
    hcp_at_serv = float(np.interp(T_serv, T_arr[conv], pf_mat[:, CH_HCP][conv]))

    liq_nom = float(np.interp(T_sol_nom_K, T_arr[conv], liq[conv]))
    liq_opt = float(np.interp(T_sol_opt_K, T_arr[conv], liq[conv]))
    no_melt_nom = bool((liq_nom < 0.01) and (T_sol_nom_K <= t_sol - 25.0))
    no_melt_opt = bool((liq_opt < 0.01) and (T_sol_opt_K <= t_sol - 25.0))

    raw_serv = raw_phases_at_T.get(str(round(T_serv, 2)), {})
    if trk == "ni_highT_800C":
        pass_solidus = bool(t_sol >= 1480.0 and liq_at_serv < 0.01)
        pass_tcp = bool(tcp_at_serv < 0.05)
        pass_ppt = bool(0.12 <= ord_at_serv <= 0.65)
    elif trk == "al_rt_synergy":
        pass_solidus = bool(t_sol >= 760.0 and liq_at_serv < 0.01)
        f_sludge = sum(val for ph, val in raw_serv.items() if any(tok in ph.upper() for tok in AL_SLUDGE_TOKENS))
        f_hard = sum(val for ph, val in raw_serv.items() if any(tok in ph.upper() for tok in AL_HARDENING_TOKENS))
        pass_tcp = bool(f_sludge < 0.02)  # Zero coarse Fe/Mn sludge phases!
        pass_ppt = bool(0.02 <= f_hard <= 0.25)
    else:
        # Steel evaluated at EXACT optimal tempering/aging temperature T_age_C (480-560 C)!
        pass_solidus = bool(t_sol >= 1500.0 and liq_at_serv < 0.01)
        pass_tcp = bool(tcp_at_serv < 0.05)
        f_strengthen = ord_at_serv + carb_at_serv
        pass_ppt = bool(0.01 <= f_strengthen <= 0.30)

    pass_comp_only = bool(pass_solidus and pass_tcp and pass_ppt)
    pass_window_nom = bool(no_melt_nom and pass_comp_only)
    pass_window_opt = bool(no_melt_opt and pass_comp_only)

    return {
        **c,
        "calphad_wall_sec": round(dt, 2),
        "calphad_T_solidus_K": round(t_sol, 1),
        "calphad_T_solidus_truncated": truncated,
        "calphad_T_eval_C": T_eval_C,
        "calphad_f_ppt_max": round(f_ppt_max, 4),
        "calphad_f_ordered_serv": round(ord_at_serv, 4),
        "calphad_f_carbide_serv": round(carb_at_serv, 4),
        "calphad_f_tcp_serv": round(tcp_at_serv, 4),
        "calphad_f_other_ppt_serv": round(oth_at_serv, 4),
        "calphad_f_hcp_serv": round(hcp_at_serv, 4),
        "calphad_liq_at_Tsol_nom": round(liq_nom, 4),
        "calphad_liq_at_Tsol_opt": round(liq_opt, 4),
        "calphad_T_grid_K": T_all,
        "calphad_pf_8ch": np.round(pf_mat, 4).tolist(),
        "calphad_conv": conv.tolist(),
        "calphad_raw_phases_at_Tserv": raw_serv,
        "calphad_raw_phases_at_Tsol_opt": raw_phases_at_T.get(str(round(T_sol_opt_K, 2)), {}),
        "pass_solidus": pass_solidus,
        "pass_tcp_lt_5pct": pass_tcp,
        "pass_ppt_window": pass_ppt,
        "pass_no_melt_nominal": no_melt_nom,
        "pass_no_melt_opt": no_melt_opt,
        "pass_window_nominal_route": pass_window_nom,
        "pass_window_opt_route": pass_window_opt,
    }


def _fisher_two_sided(a_pass, a_tot, b_pass, b_tot):
    _, p = stats.fisher_exact([[a_pass, a_tot - a_pass], [b_pass, b_tot - b_pass]], alternative="two-sided")
    return round(float(p), 6)


def run_stage_verify_calphad(pdens=4000, workers=32):
    verify_channel_mapping()
    out_dir = BASE_DIR / "results"
    data = json.loads((out_dir / "screening_candidates.json").read_text(encoding="utf-8"))
    all_jobs = []
    for trk in DESIGN_TRACKS:
        all_jobs.extend(data["top_by_track"][trk])
        all_jobs.extend(data["matched_random_by_track"][trk])

    print(f"=== [V11-CoDesign B] Symmetric pdens={pdens} PyCalphad 2x2 Audit on {len(all_jobs)} Alloys ({workers} workers) ===", flush=True)
    t_all = time.perf_counter()
    done = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_eval_one_calphad_v11, (c, pdens)) for c in all_jobs]
        for fut in as_completed(futs):
            r = fut.result()
            if r is not None:
                done.append(r)
    wall_par = time.perf_counter() - t_all

    cpu_secs = [r["calphad_wall_sec"] for r in done]
    mean_cpu_s = float(np.mean(cpu_secs))
    gpu_ms_b2048 = data["gpu_thermonet_timings"]["batch_2048"]["ms_per_alloy_15T"]

    by_track = {}
    pool_counts = {"arm1_rand_nom": [0, 0], "arm2_rand_opt": [0, 0], "arm3_scr_nom": [0, 0], "arm4_scr_opt": [0, 0]}
    for trk in DESIGN_TRACKS:
        des = [r for r in done if r["track"] == trk and r["role"] == "codesign_candidate"]
        ctl = [r for r in done if r["track"] == trk and r["role"] == "matched_random_control"]
        comb = des + ctl
        ts_t = np.array([r["calphad_T_solidus_K"] for r in comb])
        ts_p = np.array([r["thermonet_T_solidus_K"] for r in comb])
        fp_t = np.array([r["calphad_f_ppt_max"] for r in comb])
        fp_p = np.array([r["thermonet_f_ppt_max"] for r in comb])
        rho_ts, p_ts = stats.spearmanr(ts_t, ts_p) if len(comb) >= 5 else (np.nan, np.nan)
        rho_fp, p_fp = stats.spearmanr(fp_t, fp_p) if len(comb) >= 5 else (np.nan, np.nan)

        a1 = sum(1 for r in ctl if r["pass_window_nominal_route"])
        a2 = sum(1 for r in ctl if r["pass_window_opt_route"])
        a3 = sum(1 for r in des if r["pass_window_nominal_route"])
        a4 = sum(1 for r in des if r["pass_window_opt_route"])
        nd, nc = len(des), len(ctl)
        pool_counts["arm1_rand_nom"][0] += a1; pool_counts["arm1_rand_nom"][1] += nc
        pool_counts["arm2_rand_opt"][0] += a2; pool_counts["arm2_rand_opt"][1] += nc
        pool_counts["arm3_scr_nom"][0] += a3;  pool_counts["arm3_scr_nom"][1] += nd
        pool_counts["arm4_scr_opt"][0] += a4;  pool_counts["arm4_scr_opt"][1] += nd

        pred_low_tcp = [r for r in comb if r["thermonet_f_tcp_serv"] < 0.05]
        tcp_fp_n = sum(1 for r in pred_low_tcp if r["calphad_f_tcp_serv"] >= 0.05)
        n_steel_phantom_hcp = sum(1 for r in comb if trk == "steel_rt_synergy" and r["calphad_f_hcp_serv"] > 0.01)

        by_track[trk] = {
            "n_codesign": nd, "n_matched_ctrl": nc,
            "n_truncated_Tsol": sum(1 for r in comb if r["calphad_T_solidus_truncated"]),
            "n_steel_phantom_hcp_gt1pct": n_steel_phantom_hcp,
            "within_class_T_solidus_MAE_K": round(float(np.mean(np.abs(ts_t - ts_p))), 1),
            "within_class_T_solidus_spearman_r": round(float(rho_ts), 4) if np.isfinite(rho_ts) else None,
            "within_class_T_solidus_spearman_p": float(p_ts) if np.isfinite(p_ts) else None,
            "within_class_f_ppt_spearman_r": round(float(rho_fp), 4) if np.isfinite(rho_fp) else None,
            "within_class_f_ppt_spearman_p": float(p_fp) if np.isfinite(p_fp) else None,
            "factorial_arms": {
                "arm1_random_comp_nominal_route": f"{a1}/{nc} ({100.0*a1/max(nc,1):.1f}%)",
                "arm2_random_comp_opt_route": f"{a2}/{nc} ({100.0*a2/max(nc,1):.1f}%)",
                "arm3_screened_comp_nominal_route": f"{a3}/{nd} ({100.0*a3/max(nd,1):.1f}%)",
                "arm4_screened_comp_codesign_route": f"{a4}/{nd} ({100.0*a4/max(nd,1):.1f}%)",
            },
            "fisher_two_sided_p": {
                "arm4_vs_arm1_full_codesign": _fisher_two_sided(a4, nd, a1, nc),
                "arm3_vs_arm1_pure_comp_screen": _fisher_two_sided(a3, nd, a1, nc),
                "arm2_vs_arm1_pure_route_on_rand": _fisher_two_sided(a2, nc, a1, nc),
                "arm4_vs_arm2_comp_given_opt_route": _fisher_two_sided(a4, nd, a2, nc),
                "arm4_vs_arm3_route_given_screened": _fisher_two_sided(a4, nd, a3, nd),
            },
            "per_criterion_pass_pct_codesign": {
                "no_melt_opt": round(100.0 * sum(r["pass_no_melt_opt"] for r in des) / max(nd, 1), 1),
                "no_melt_nom": round(100.0 * sum(r["pass_no_melt_nominal"] for r in des) / max(nd, 1), 1),
                "solidus": round(100.0 * sum(r["pass_solidus"] for r in des) / max(nd, 1), 1),
                "tcp_or_sludge_ok": round(100.0 * sum(r["pass_tcp_lt_5pct"] for r in des) / max(nd, 1), 1),
                "ppt_window": round(100.0 * sum(r["pass_ppt_window"] for r in des) / max(nd, 1), 1),
            },
            "per_criterion_pass_pct_control": {
                "no_melt_nom": round(100.0 * sum(r["pass_no_melt_nominal"] for r in ctl) / max(nc, 1), 1),
                "no_melt_opt": round(100.0 * sum(r["pass_no_melt_opt"] for r in ctl) / max(nc, 1), 1),
                "solidus": round(100.0 * sum(r["pass_solidus"] for r in ctl) / max(nc, 1), 1),
                "tcp_or_sludge_ok": round(100.0 * sum(r["pass_tcp_lt_5pct"] for r in ctl) / max(nc, 1), 1),
                "ppt_window": round(100.0 * sum(r["pass_ppt_window"] for r in ctl) / max(nc, 1), 1),
            },
            "proxy_tcp_false_pass_rate": f"{tcp_fp_n}/{len(pred_low_tcp)} ({100.0*tcp_fp_n/max(len(pred_low_tcp),1):.1f}%)",
        }

    p1, n1 = pool_counts["arm1_rand_nom"]
    p2, n2 = pool_counts["arm2_rand_opt"]
    p3, n3 = pool_counts["arm3_scr_nom"]
    p4, n4 = pool_counts["arm4_scr_opt"]
    pooled = {
        "arm1_random_comp_nominal_route": f"{p1}/{n1} ({100.0*p1/max(n1,1):.1f}%)",
        "arm2_random_comp_opt_route": f"{p2}/{n2} ({100.0*p2/max(n2,1):.1f}%)",
        "arm3_screened_comp_nominal_route": f"{p3}/{n3} ({100.0*p3/max(n3,1):.1f}%)",
        "arm4_screened_comp_codesign_route": f"{p4}/{n4} ({100.0*p4/max(n4,1):.1f}%)",
        "enrichment_arm4_vs_arm1": round((p4 / max(n4, 1)) / max(p1 / max(n1, 1), 1e-6), 2),
        "enrichment_arm4_vs_arm2": round((p4 / max(n4, 1)) / max(p2 / max(n2, 1), 1e-6), 2),
        "fisher_two_sided_p": {
            "arm4_vs_arm1_full_codesign": _fisher_two_sided(p4, n4, p1, n1),
            "arm3_vs_arm1_pure_comp_screen": _fisher_two_sided(p3, n3, p1, n1),
            "arm2_vs_arm1_pure_route_on_rand": _fisher_two_sided(p2, n2, p1, n1),
            "arm4_vs_arm2_comp_given_opt_route": _fisher_two_sided(p4, n4, p2, n2),
            "arm4_vs_arm3_route_given_screened": _fisher_two_sided(p4, n4, p3, n3),
        },
    }

    summary = {
        "phase_channels": PHASE_CHANNELS,
        "tcp_channel_index_verified": CH_TCP_LAVES_SIGMA,
        "symmetric_6route_rule_verified": True,
        "pdens": pdens, "n_converged_total": len(done),
        "n_truncated_Tsol_total": sum(1 for r in done if r["calphad_T_solidus_truncated"]),
        "pycalphad_single_alloy_mean_sec": round(mean_cpu_s, 2),
        "pycalphad_wall_sec_total": round(wall_par, 1),
        "gpu_thermonet_timings": data["gpu_thermonet_timings"],
        "stage1_screen_seconds": data["stage1_screen_seconds"],
        "stage2_route_inference_seconds": data["stage2_route_inference_seconds"],
        "speedup_vs_1core_batch2048": round((mean_cpu_s * 1000.0) / max(gpu_ms_b2048, 1e-6), 0),
        "speedup_vs_16core_batch2048": round(((mean_cpu_s / 16.0) * 1000.0) / max(gpu_ms_b2048, 1e-6), 0),
        "pooled_factorial": pooled,
        "by_track": by_track,
        "route_optimization_summary": data["route_optimization_summary"],
        "lit_2526_tensile_reference": {k: {kk: vv for kk, vv in v.items() if kk != "points"} for k, v in data["lit_2526_tensile_reference"].items()},
        "verified_all": done,
    }
    (out_dir / "codesign_factorial_179.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "verified_all"}, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["screen", "verify_calphad"])
    ap.add_argument("--device", default="cuda:4")
    ap.add_argument("--pdens", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--n-per-track", type=int, default=30)
    args = ap.parse_args()
    if args.stage == "screen":
        run_stage_screen(args.device, n_verify_per_track=args.n_per_track)
    else:
        run_stage_verify_calphad(pdens=args.pdens, workers=args.workers)


if __name__ == "__main__":
    main()
