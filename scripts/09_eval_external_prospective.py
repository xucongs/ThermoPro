#!/usr/bin/env python3
"""Evaluate frozen <=2024 models on the independent external prospective open-access cohort."""

import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
import math
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / ".pydeps"))
sys.path.insert(0, str(BASE_DIR / ".pydeps_tabpfn"))
sys.path.insert(0, str(BASE_DIR / "src"))

import numpy as np
import pandas as pd
import torch
from scipy import stats

import train_utils_v6 as tu6
from analyze_v8_discovery import doi_bootstrap_interaction_in_vs_out, doi_bootstrap_rmse_diff
from thermopro.tdb_domain import load_all_tdb_assessed_maps, select_best_assessed_tdb
from build_dataset import build_element_graph_and_globals, build_process_graph, load_physics_tables
from build_dataset_v4 import compute_extra_global_physics, norm_phase_id
from build_dataset_v6 import dedup_key, has_real_numerical_process
from build_dataset_v8 import check_record_chemistry_and_provenance
from data_curation_v4 import classify_metal_class
from eval_preregistered_prospective_v10 import fit_hybrid_ple_fourier, transform_hybrid_ple_fourier
from run_v6_baselines_oof import extract_thermonet_tabular_features, fit_predict_tabpfn_full_bag
from run_v7_fair_baselines import EXCL_4G, build_aligned_matrix, fit_predict_catboost_mae, fit_predict_lgb_mae
from thermopro.batch_utils import split_train_val_by_group

TOP_ELEMS = [
    "Fe", "C", "Cr", "Ni", "Mo", "Mn", "Si", "V", "Al", "Co", "Ti", "Nb", "Cu", "W",
    "Ta", "Hf", "Zr", "Mg", "Zn", "N", "B", "P", "S", "Sn", "Sc", "Li", "Be", "O",
]


def build_prospective_graphs_and_tab(records: list, meta: dict):
    miedema_pair, el_props = load_physics_tables(BASE_DIR / "data/raw")
    tdb_maps = load_all_tdb_assessed_maps(BASE_DIR / "data/calphad_tdbs")
    graphs, tab_rows = [], []

    for idx, r in enumerate(records):
        # Enforce V11 purely stoichiometric metal_class!
        mc, af = classify_metal_class(r["comp_at"], "")
        r["metal_class"] = mc
        r["alloy_family"] = af

        syms, comp_x, comp_ei, comp_ea, gc_14, magpie = build_element_graph_and_globals(r["comp_at"], miedema_pair, el_props)
        extra_6, extra_tab = compute_extra_global_physics(r["comp_at"], float(r["T_m_K"]), miedema_pair, el_props)
        gc_20 = np.concatenate([gc_14, extra_6], axis=0)
        step_ids, proc_x, proc_ei, proc_ea, tab_proc = build_process_graph(r["process_steps"])

        T_t = float(r.get("test_temp_C", 25.0))
        T_m = float(r["T_m_K"])
        t_hom = (T_t + 273.15) / max(T_m, 500.0)
        t_ref_hom = 298.15 / max(T_m, 500.0)
        tau_hot = max(0.0, t_hom - t_ref_hom)
        tau_cryo = max(0.0, t_ref_hom - t_hom)
        tm = r.get("test_mode", "T")
        is_spec = float(r.get("is_spec_minimum", 0.0))
        sr = math.log10(max(float(r.get("strain_rate") or 1e-3), 1e-7))
        ctx_10 = np.array([
            T_t / 1000.0, t_hom, tau_hot, tau_cryo,
            1.0 if tm == "T" else 0.0, 1.0 if tm == "C" else 0.0, 1.0 if tm == "U" else 0.0,
            is_spec, float(extra_6[0]), (sr + 3.0) / 3.0,
        ], dtype=np.float32)

        ph_id = norm_phase_id(r.get("phase_class") or r.get("phase_label"))
        gs = r.get("grain_size_um")
        y_hp = (-0.5 * math.log10(max(float(gs), 0.05))) if (gs is not None and float(gs) > 0) else float("nan")
        doa_tk = select_best_assessed_tdb(r["comp_at"], mc, tdb_maps, min_frac=0.02)

        graphs.append({
            "idx": idx, "sample_id": r["sample_id"], "source": r.get("source", "crosspub_v11"),
            "publisher": r.get("publisher", "Other OA"), "journal": r.get("journal", ""),
            "metal_class": mc, "alloy_family": af,
            "alloy_name": r.get("alloy_name", r["canonical_formula"]),
            "canonical_formula": r["canonical_formula"], "comp_group_key": r["comp_group_key"],
            "comp_at": r["comp_at"], "process_sig": r["process_sig"],
            "raw_process_text": r.get("raw_process_text", ""),
            "pub_year": int(r.get("pub_year", 2025)),
            "in_assessed_tdb_domain": bool(doa_tk is not None),
            "assessed_tdb_key": doa_tk or "OUT_OF_TDB_DOMAIN",
            "doi": r.get("doi", ""), "T_m_K": T_m, "test_temp_C": T_t, "test_mode": tm,
            "elem_symbols": syms,
            "comp_x": torch.tensor(comp_x, dtype=torch.float32),
            "comp_edge_index": torch.tensor(comp_ei, dtype=torch.long),
            "comp_edge_attr": torch.tensor(comp_ea, dtype=torch.float32),
            "global_comp": torch.tensor(gc_20, dtype=torch.float32),
            "step_types": [s["step_type"] for s in r["process_steps"]],
            "proc_step_ids": torch.tensor(step_ids, dtype=torch.long),
            "proc_x": torch.tensor(proc_x, dtype=torch.float32),
            "proc_edge_index": torch.tensor(proc_ei, dtype=torch.long),
            "proc_edge_attr": torch.tensor(proc_ea, dtype=torch.float32),
            "test_ctx": torch.tensor(ctx_10, dtype=torch.float32),
            "y_ys": float(r["YS_MPa"]) if r.get("YS_MPa") is not None else float("nan"),
            "y_uts": float(r["UTS_MPa"]) if r.get("UTS_MPa") is not None else float("nan"),
            "y_el": float(r["EL_pct"]) if r.get("EL_pct") is not None else float("nan"),
            "y_hv": float(r["HV"]) if r.get("HV") is not None else float("nan"),
            "y_phase": int(ph_id), "y_hp": float(y_hp),
            "grain_size_um": float(gs) if (gs is not None and float(gs) > 0) else float("nan"),
        })

        trow = {}
        for e in TOP_ELEMS:
            c = float(r["comp_at"].get(e, 0.0))
            trow[f"at_{e}"] = c
            trow[f"log_at_{e}"] = math.log10(c + 1e-4)
        trow.update(magpie)
        trow.update(extra_tab)
        trow.update(tab_proc)
        trow.update({
            "test_temp_C": T_t, "test_homologous_T": t_hom,
            "test_tau_hot": tau_hot, "test_tau_cryo": tau_cryo,
            "test_mode_T": float(tm == "T"), "test_mode_C": float(tm == "C"),
            "test_mode_U": float(tm == "U"), "is_spec_minimum": is_spec,
            "log_strain_rate": sr,
        })
        tab_rows.append(trow)

    df = pd.DataFrame(tab_rows).fillna(0.0)
    for col in meta["feature_cols"]:
        if col not in df.columns:
            df[col] = 0.0
    return graphs, df


def compute_group_regrets(groups, pred_ys):
    reg, hit = [], []
    for g in groups:
        idxs = g["idxs"]
        yt = np.array([g["y_ys"][k] for k in range(len(idxs))], dtype=float)
        yp = np.array([pred_ys[i] for i in idxs], dtype=float)
        best_true = float(np.max(yt))
        pick = int(np.argmax(yp))
        r = best_true - float(yt[pick])
        reg.append(r)
        hit.append(1.0 if r <= 1e-6 else 0.0)
    return np.asarray(reg, dtype=float), np.asarray(hit, dtype=float)


def doi_bootstrap_paired_regret(groups, reg_a, reg_b, n_boot=5000, seed=42):
    """Paired DOI-clustered bootstrap for mean(reg_a) - mean(reg_b). Negative => A better."""
    if len(groups) < 3:
        return None
    cl = defaultdict(list)
    for gi, g in enumerate(groups):
        cl[g["doi"]].append(gi)
    clusters = [np.array(v, dtype=int) for v in cl.values()]
    K = len(clusters)
    c_sa = np.array([reg_a[c].sum() for c in clusters])
    c_sb = np.array([reg_b[c].sum() for c in clusters])
    c_n = np.array([len(c) for c in clusters], dtype=float)
    rng = np.random.RandomState(seed)
    w = rng.multinomial(K, np.full(K, 1.0 / K), size=n_boot).astype(float)
    denom = np.maximum(w @ c_n, 1.0)
    diffs = (w @ c_sa) / denom - (w @ c_sb) / denom
    obs = float(reg_a.mean() - reg_b.mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = min(max(float(2.0 * min(np.mean(diffs >= 0.0), np.mean(diffs <= 0.0))), 1.0 / (n_boot + 1)), 1.0)
    return {
        "n_groups": len(groups), "n_dois": K,
        "mean_a": round(float(reg_a.mean()), 2), "mean_b": round(float(reg_b.mean()), 2),
        "delta": round(obs, 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "p_doi": round(p_two, 5),
    }


def doi_bootstrap_regret_interaction(groups, reg_with, reg_base, in_doa_arr, n_boot=5000, seed=42):
    in_m = np.asarray(in_doa_arr, dtype=bool)
    if in_m.sum() < 5 or (~in_m).sum() < 5:
        return None
    cl = defaultdict(list)
    for gi, g in enumerate(groups):
        cl[g["doi"]].append(gi)
    clusters = [np.array(v, dtype=int) for v in cl.values()]
    K = len(clusters)
    in_dw = np.array([(reg_with[c][in_m[c]] - reg_base[c][in_m[c]]).sum() for c in clusters])
    in_n = np.array([in_m[c].sum() for c in clusters], dtype=float)
    ou_dw = np.array([(reg_with[c][~in_m[c]] - reg_base[c][~in_m[c]]).sum() for c in clusters])
    ou_n = np.array([(~in_m[c]).sum() for c in clusters], dtype=float)
    rng = np.random.RandomState(seed)
    w = rng.multinomial(K, np.full(K, 1.0 / K), size=n_boot).astype(float)
    ni, no = w @ in_n, w @ ou_n
    ok = (ni >= 3) & (no >= 3)
    bi = (w[ok] @ in_dw) / ni[ok]
    bo = (w[ok] @ ou_dw) / no[ok]
    bint = bi - bo
    d_in = float((reg_with[in_m] - reg_base[in_m]).mean())
    d_out = float((reg_with[~in_m] - reg_base[~in_m]).mean())
    p_int = min(max(float(2.0 * min(np.mean(bint >= 0.0), np.mean(bint <= 0.0))), 1.0 / (len(bint) + 1)), 1.0)
    return {
        "n_in_doa": int(in_m.sum()), "n_out_doa": int((~in_m).sum()),
        "delta_in_doa": round(d_in, 2), "delta_out_doa": round(d_out, 2),
        "interaction_in_minus_out": round(d_in - d_out, 2),
        "ci95_interaction": [round(float(np.percentile(bint, 2.5)), 2), round(float(np.percentile(bint, 97.5)), 2)],
        "p_interaction": round(p_int, 5),
    }


def reg_metrics(yt, yp):
    m = np.isfinite(yt) & np.isfinite(yp)
    if m.sum() < 3:
        return {"n": int(m.sum())}
    e = yp[m] - yt[m]
    rmse = float(np.sqrt(np.mean(e ** 2)))
    mae = float(np.mean(np.abs(e)))
    ss_tot = float(np.sum((yt[m] - yt[m].mean()) ** 2))
    r2 = 1.0 - float(np.sum(e ** 2)) / max(ss_tot, 1e-9)
    return {"n": int(m.sum()), "rmse": round(rmse, 2), "mae": round(mae, 2), "r2": round(r2, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crosspub-jsonl", default=str(BASE_DIR / "data/alloyproc/alloyproc_external_prospective_667.jsonl"))
    ap.add_argument("--data-dir", default=str(BASE_DIR / "data/alloyproc"))
    ap.add_argument("--out-dir", default=str(BASE_DIR / "results"))
    ap.add_argument("--thermo-ckpt", default=str(BASE_DIR / "checkpoints/thermopro_eq_production.pt"))
    ap.add_argument("--device", default="cuda:2")
    args = ap.parse_args()

    t0 = time.time()
    d_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    v11_csv = d_dir / "tabular_features_v11.csv"
    orig_fn = tu6.load_raw_phys_rt_matrix
    tu6.load_raw_phys_rt_matrix = lambda m, csv_path=None: orig_fn(m, csv_path=v11_csv if csv_path is None else csv_path)
    tu6._ensure_cudnn_ok(device)

    hist_graphs = torch.load(d_dir / "alloyproc_graphs.pt", weights_only=False)
    hist_df = pd.read_csv(v11_csv)
    meta = json.loads((d_dir / "alloyproc_feature_metadata.json").read_text(encoding="utf-8"))
    splits = json.loads((d_dir / "alloyproc_splits.json").read_text(encoding="utf-8"))
    tr_idx = splits["prospective_2025_2026_blind"]["train_clean_hist_le2024"]

    # Build AlloyProc DOI blocklist (all DOIs in alloyproc)
    alloyproc_dois = {(g.get("doi") or "").lower().strip() for g in hist_graphs if g.get("doi")}
    hist_gks = {hist_graphs[i]["comp_group_key"] for i in tr_idx}

    # Filter cross-publisher prospective corpus strictly (0% Elsevier, 0% AlloyProc overlap, dedup)
    raw_cp = [json.loads(l) for l in open(args.crosspub_jsonl, encoding="utf-8") if l.strip()]
    clean_cp, seen_dk = [], set()
    c_masked = 0
    for r in raw_cp:
        doi = (r.get("doi") or "").lower().strip()
        if not doi or doi.startswith("10.1016/") or doi in alloyproc_dois:
            continue
        if r.get("YS_MPa") is None or not has_real_numerical_process(r):
            continue
        if check_record_chemistry_and_provenance(r):
            continue
        mc, _ = classify_metal_class(r["comp_at"], "")
        if mc == "aluminum" and float(r["YS_MPa"]) > 850.0:
            continue
        dk = dedup_key(r)
        if dk in seen_dk:
            continue
        seen_dk.add(dk)
        if r.get("test_mode") == "C" and r.get("UTS_MPa") is not None:
            r["UCS_MPa"] = r["UTS_MPa"]
            r["UTS_MPa"] = None
            c_masked += 1
        clean_cp.append(r)

    cp_graphs, cp_df = build_prospective_graphs_and_tab(clean_cp, meta)
    N_hist = len(hist_graphs)
    N_cp = len(cp_graphs)
    cp_indices = list(range(N_hist, N_hist + N_cp))
    combo_graphs = hist_graphs + cp_graphs
    combo_df = pd.concat([hist_df[meta["feature_cols"]], cp_df[meta["feature_cols"]]], ignore_index=True)

    print(f"[Prospective-V11] N={N_cp} clean non-Elsevier records across {len({g['doi'] for g in cp_graphs})} DOIs", flush=True)
    print(f"  metal_class dist: {dict(Counter(g['metal_class'] for g in cp_graphs))}", flush=True)
    print(f"  publisher dist:   {dict(Counter(g['publisher'] for g in cp_graphs))}", flush=True)
    print(f"  In-DoA={sum(g['in_assessed_tdb_domain'] for g in cp_graphs)}, Out-DoA={sum(not g['in_assessed_tdb_domain'] for g in cp_graphs)}", flush=True)

    # Extract V11 features (aligned tabular + V11 32-d ThermoNet tabular)
    X_al, _ = build_aligned_matrix(combo_df, meta["feature_cols"], EXCL_4G)
    X_th = extract_thermonet_tabular_features(combo_graphs, meta, args.thermo_ckpt, device=device)
    X_al_th = np.concatenate([X_al, X_th], axis=1)

    # Fit & predict all 6 tabular models strictly on tr_idx (<=2024)
    preds = {}
    preds["CatBoost_MAE"] = fit_predict_catboost_mae(X_al, combo_graphs, tr_idx, cp_indices, seed=42)
    preds["CatBoost_Thermo"] = fit_predict_catboost_mae(X_al_th, combo_graphs, tr_idx, cp_indices, seed=42)
    preds["LightGBM_MAE"] = fit_predict_lgb_mae(X_al, combo_graphs, tr_idx, cp_indices, seed=42)
    preds["LightGBM_Thermo"] = fit_predict_lgb_mae(X_al_th, combo_graphs, tr_idx, cp_indices, seed=42)
    preds["TabPFN_v2"] = fit_predict_tabpfn_full_bag(X_al, combo_graphs, tr_idx, cp_indices, device=device, seed=42)
    preds["TabPFN_Thermo"] = fit_predict_tabpfn_full_bag(X_al_th, combo_graphs, tr_idx, cp_indices, device=device, seed=42)

    # Fit & predict 3-seed Alloy-ProGFM (with & without ThermoNet) strictly on tr_idx (<=2024)
    rt_cols = [c for c in meta["feature_cols"] if c not in tu6.EXCLUDED_RT_COLS]
    X_combo_rt = np.nan_to_num(combo_df[rt_cols].to_numpy(dtype=np.float32), nan=0.0)
    for j, c in enumerate(rt_cols):
        if c.startswith("proc_cnt_"):
            X_combo_rt[:, j] = np.log1p(np.clip(X_combo_rt[:, j], 0.0, 10.0))

    combo_bank_th = tu6.get_thermo_augmented_bank(combo_graphs, meta, args.thermo_ckpt, device=device, use_thermo=True)
    combo_bank_no = tu6.get_thermo_augmented_bank(combo_graphs, meta, None, device=device, use_thermo=False)

    for tag_m, use_th, ck_use, bk_use in [
        ("AlloyProGFM", True, args.thermo_ckpt, combo_bank_th),
        ("AlloyProGFM_NoThermo", False, None, combo_bank_no),
    ]:
        seed_preds = []
        for s in (42, 43, 44):
            m, cs, _, _ = tu6.train_alloy_progfm_v6(
                hist_graphs, tr_idx, meta, thermo_ckpt=ck_use, epochs=90, seed=s, device=device,
                model_kwargs=None if use_th else {"use_thermo_pretrain": False},
            )
            tr_sub, _ = split_train_val_by_group(hist_graphs, tr_idx, val_frac=0.12, seed=s)
            ple_p = fit_hybrid_ple_fourier(X_combo_rt[tr_sub], n_bins=8)
            X_enc_cp = transform_hybrid_ple_fourier(X_combo_rt[cp_indices], ple_p)
            # Build dense full matrix for indexing by cp_indices
            X_enc_all = np.zeros((len(combo_graphs), X_enc_cp.shape[1]), dtype=np.float32)
            X_enc_all[cp_indices] = X_enc_cp
            pr_gpu = torch.tensor(X_enc_all, dtype=torch.float32, device=device)
            seed_preds.append(tu6.predict_v6(m, combo_graphs, cp_indices, device=device, conformal_scales=cs, bank=bk_use, phys_rt_gpu=pr_gpu))
        preds[tag_m] = {k: np.mean([sp[k] for sp in seed_preds], axis=0) for k in ("ys", "uts", "el", "ys_std", "ys_pi90_lo", "ys_pi90_hi")}

    preds["Dual50_Thermo"] = {k: 0.5 * (preds["AlloyProGFM"][k] + preds["TabPFN_Thermo"][k]) for k in ("ys", "uts", "el")}
    preds["Dual50_Base"] = {k: 0.5 * (preds["AlloyProGFM_NoThermo"][k] + preds["TabPFN_v2"][k]) for k in ("ys", "uts", "el")}

    # Save per-sample prospective predictions NPZ!
    npz_d = {"in_doa": np.array([g["in_assessed_tdb_domain"] for g in cp_graphs], dtype=bool)}
    for mn, pd_m in preds.items():
        for k, arr in pd_m.items():
            npz_d[f"{mn}__{k}"] = np.asarray(arr, dtype=np.float32)
    np.savez_compressed(out_dir / "oof_v11_prospective_crosspub.npz", **npz_d)

    # 1. Cross-alloy accuracy (All, In-DoA, Out-of-DoA) + Direct In-vs-Out interaction tests!
    yt_ys = np.array([g["y_ys"] for g in cp_graphs], dtype=float)
    yt_uts = np.array([g["y_uts"] for g in cp_graphs], dtype=float)
    yt_el = np.array([g["y_el"] for g in cp_graphs], dtype=float)
    in_doa_arr = np.array([g["in_assessed_tdb_domain"] for g in cp_graphs], dtype=bool)
    all_idx_local = list(range(N_cp))

    cross_alloy = {}
    for sub_name, mask in [("all", np.ones(N_cp, dtype=bool)), ("in_tdb_doa", in_doa_arr), ("out_of_tdb_doa", ~in_doa_arr)]:
        sub_idxs = [i for i in range(N_cp) if mask[i]]
        cross_alloy[sub_name] = {
            "n_records": len(sub_idxs),
            "n_dois": len({cp_graphs[i]["doi"] for i in sub_idxs}),
            "models": {
                mn: {
                    "YS": reg_metrics(yt_ys[mask], preds[mn]["ys"][mask]),
                    "UTS": reg_metrics(yt_uts[mask], preds[mn]["uts"][mask]),
                    "EL": reg_metrics(yt_el[mask], preds[mn]["el"][mask]),
                }
                for mn in preds
            },
        }

    cross_alloy_paired = {}
    for label, ma, mb in [
        ("ProGFM_vs_NoTh", "AlloyProGFM", "AlloyProGFM_NoThermo"),
        ("TP_Th_vs_TP", "TabPFN_Thermo", "TabPFN_v2"),
        ("CB_Th_vs_CB", "CatBoost_Thermo", "CatBoost_MAE"),
        ("LGB_Th_vs_LGB", "LightGBM_Thermo", "LightGBM_MAE"),
        ("ProGFM_vs_TabPFN", "AlloyProGFM", "TabPFN_v2"),
        ("ProGFM_vs_CatBoost", "AlloyProGFM", "CatBoost_MAE"),
        ("NoTh_vs_TabPFN", "AlloyProGFM_NoThermo", "TabPFN_v2"),
        ("NoTh_vs_CatBoost", "AlloyProGFM_NoThermo", "CatBoost_MAE"),
        ("Dual50_Th_vs_TabPFN", "Dual50_Thermo", "TabPFN_v2"),
        ("Dual50_Th_vs_CatBoost", "Dual50_Thermo", "CatBoost_MAE"),
    ]:
        cross_alloy_paired[label] = {
            "all": doi_bootstrap_rmse_diff(cp_graphs, all_idx_local, yt_ys, preds[ma]["ys"], preds[mb]["ys"]),
            "in_doa": doi_bootstrap_rmse_diff(cp_graphs, [i for i in all_idx_local if in_doa_arr[i]], yt_ys[in_doa_arr], preds[ma]["ys"][in_doa_arr], preds[mb]["ys"][in_doa_arr]),
            "out_doa": doi_bootstrap_rmse_diff(cp_graphs, [i for i in all_idx_local if not in_doa_arr[i]], yt_ys[~in_doa_arr], preds[ma]["ys"][~in_doa_arr], preds[mb]["ys"][~in_doa_arr]),
        }

    cross_alloy_interactions = {
        "ProGFM_vs_NoTh": doi_bootstrap_interaction_in_vs_out(cp_graphs, all_idx_local, yt_ys, preds["AlloyProGFM"]["ys"], preds["AlloyProGFM_NoThermo"]["ys"], in_doa_arr),
        "TP_Th_vs_TP": doi_bootstrap_interaction_in_vs_out(cp_graphs, all_idx_local, yt_ys, preds["TabPFN_Thermo"]["ys"], preds["TabPFN_v2"]["ys"], in_doa_arr),
        "CB_Th_vs_CB": doi_bootstrap_interaction_in_vs_out(cp_graphs, all_idx_local, yt_ys, preds["CatBoost_Thermo"]["ys"], preds["CatBoost_MAE"]["ys"], in_doa_arr),
    }

    # Frozen split-conformal coverage on cross-publisher cohort
    p_fm = preds["AlloyProGFM"]
    lo, hi, sd = p_fm["ys_pi90_lo"], p_fm["ys_pi90_hi"], p_fm["ys_std"]
    m_c = np.isfinite(yt_ys) & np.isfinite(lo) & np.isfinite(hi)
    rho_c, _ = stats.spearmanr(sd[m_c], np.abs(yt_ys[m_c] - p_fm["ys"][m_c]))
    conformal_cp = {
        "n": int(m_c.sum()),
        "cov_pct": round(float(100.0 * np.mean((yt_ys[m_c] >= lo[m_c]) & (yt_ys[m_c] <= hi[m_c]))), 2),
        "mean_width_MPa": round(float(np.mean(hi[m_c] - lo[m_c])), 1),
        "winkler_90": round(float(np.mean((hi[m_c] - lo[m_c]) + 20.0 * np.maximum(lo[m_c] - yt_ys[m_c], 0.0) + 20.0 * np.maximum(yt_ys[m_c] - hi[m_c], 0.0))), 1),
        "spearman_std_abserr": round(float(rho_c), 4) if np.isfinite(rho_c) else 0.0,
    }

    # 2. Multi-Route Selection Benchmark (same DOI + comp_group_key + T + test_mode, >=2 distinct process_sig, spread >= 20 MPa)
    by_grp = defaultdict(list)
    for i, g in enumerate(cp_graphs):
        if math.isfinite(g["y_ys"]):
            key = (g["doi"].lower(), g["comp_group_key"], round(g["test_temp_C"], 0), g["test_mode"])
            by_grp[key].append(i)

    groups = []
    for key, idxs in sorted(by_grp.items()):
        sigs = {cp_graphs[i]["process_sig"] for i in idxs}
        ys_vals = [cp_graphs[i]["y_ys"] for i in idxs]
        if len(sigs) >= 2 and (max(ys_vals) - min(ys_vals)) >= 20.0:
            # Collapse identical process_sig within group by mean YS (picking first idx)
            by_sig = defaultdict(list)
            for i in idxs:
                by_sig[cp_graphs[i]["process_sig"]].append(i)
            rep_idxs = [v[0] for v in by_sig.values()]
            rep_ys = [float(np.mean([cp_graphs[j]["y_ys"] for j in v])) for v in by_sig.values()]
            if len(rep_idxs) >= 2 and (max(rep_ys) - min(rep_ys)) >= 20.0:
                g0 = cp_graphs[rep_idxs[0]]
                groups.append({
                    "doi": g0["doi"].lower(), "publisher": g0["publisher"], "journal": g0["journal"],
                    "alloy": g0["alloy_name"], "metal_class": g0["metal_class"],
                    "in_doa": bool(g0["in_assessed_tdb_domain"]), "tdb_key": g0["assessed_tdb_key"],
                    "temp_C": g0["test_temp_C"], "mode": g0["test_mode"],
                    "idxs": rep_idxs, "y_ys": rep_ys,
                    "random_exp_regret": float(max(rep_ys) - np.mean(rep_ys)),
                    "random_exp_hit": float(1.0 / len(rep_idxs)),
                })

    rand_reg = np.array([g["random_exp_regret"] for g in groups], dtype=float)
    grp_in_doa = np.array([g["in_doa"] for g in groups], dtype=bool)
    reg_by_m, hit_by_m = {}, {}
    mr_table = {}
    for mn in preds:
        rg, ht = compute_group_regrets(groups, preds[mn]["ys"])
        reg_by_m[mn], hit_by_m[mn] = rg, ht
        k10 = max(1, int(math.ceil(0.10 * len(rg))))
        cvar10 = float(np.sort(rg)[-k10:].mean())
        vs_rand = doi_bootstrap_paired_regret(groups, rg, rand_reg)
        mr_table[mn] = {
            "mean_regret_MPa": round(float(rg.mean()), 2),
            "pct_reduction_vs_random": round(100.0 * (1.0 - float(rg.mean()) / max(float(rand_reg.mean()), 1e-6)), 1),
            "cvar10_MPa": round(cvar10, 1),
            "p_ge_300_pct": round(100.0 * float(np.mean(rg >= 300.0)), 2),
            "top1_hit_pct": round(100.0 * float(ht.mean()), 1),
            "vs_random_p_doi": vs_rand["p_doi"] if vs_rand else None,
        }

    mr_paired = {}
    for label, ma, mb in [
        ("TP_Th_vs_TP", "TabPFN_Thermo", "TabPFN_v2"),
        ("CB_Th_vs_CB", "CatBoost_Thermo", "CatBoost_MAE"),
        ("LGB_Th_vs_LGB", "LightGBM_Thermo", "LightGBM_MAE"),
        ("ProGFM_vs_NoTh", "AlloyProGFM", "AlloyProGFM_NoThermo"),
        ("ProGFM_vs_TabPFN", "AlloyProGFM", "TabPFN_v2"),
        ("ProGFM_vs_TP_Th", "AlloyProGFM", "TabPFN_Thermo"),
        ("ProGFM_vs_CatBoost", "AlloyProGFM", "CatBoost_MAE"),
        ("ProGFM_vs_LightGBM", "AlloyProGFM", "LightGBM_MAE"),
        ("NoTh_vs_TabPFN", "AlloyProGFM_NoThermo", "TabPFN_v2"),
        ("NoTh_vs_TP_Th", "AlloyProGFM_NoThermo", "TabPFN_Thermo"),
        ("NoTh_vs_CatBoost", "AlloyProGFM_NoThermo", "CatBoost_MAE"),
        ("NoTh_vs_LightGBM", "AlloyProGFM_NoThermo", "LightGBM_MAE"),
    ]:
        mr_paired[label] = {
            "all": doi_bootstrap_paired_regret(groups, reg_by_m[ma], reg_by_m[mb]),
            "in_doa": doi_bootstrap_paired_regret([g for g, m in zip(groups, grp_in_doa) if m], reg_by_m[ma][grp_in_doa], reg_by_m[mb][grp_in_doa]),
            "out_doa": doi_bootstrap_paired_regret([g for g, m in zip(groups, grp_in_doa) if not m], reg_by_m[ma][~grp_in_doa], reg_by_m[mb][~grp_in_doa]),
        }

    mr_interactions = {
        "TP_Th_vs_TP": doi_bootstrap_regret_interaction(groups, reg_by_m["TabPFN_Thermo"], reg_by_m["TabPFN_v2"], grp_in_doa),
        "ProGFM_vs_NoTh": doi_bootstrap_regret_interaction(groups, reg_by_m["AlloyProGFM"], reg_by_m["AlloyProGFM_NoThermo"], grp_in_doa),
    }

    # Win/Loss/Tie for primary TP+Th vs TP
    diff_tp = reg_by_m["TabPFN_Thermo"] - reg_by_m["TabPFN_v2"]
    wlt = {
        "n_improved": int(np.sum(diff_tp < -1e-6)),
        "n_degraded": int(np.sum(diff_tp > 1e-6)),
        "n_tied": int(np.sum(np.abs(diff_tp) <= 1e-6)),
    }

    # Extract CLEAN verified IN-DOA multi-route failure & improvement cases (with known step temperatures!)
    verified_in_doa_cases = []
    for gi, g in enumerate(groups):
        if not g["in_doa"]:
            continue
        # Ensure every route has at least one known thermal temperature
        all_have_T = all((cp_graphs[i]["proc_x"][:, 1] > 0.5).any().item() for i in g["idxs"])
        if not all_have_T:
            continue
        d_reg = float(reg_by_m["TabPFN_Thermo"][gi] - reg_by_m["TabPFN_v2"][gi])
        if abs(d_reg) >= 20.0:
            verified_in_doa_cases.append({
                "doi": g["doi"], "publisher": g["publisher"], "alloy": g["alloy"],
                "metal_class": g["metal_class"], "tdb_key": g["tdb_key"], "in_doa": True,
                "temp_C": g["temp_C"], "mode": g["mode"],
                "TP_regret": round(float(reg_by_m["TabPFN_v2"][gi]), 1),
                "TP_Th_regret": round(float(reg_by_m["TabPFN_Thermo"][gi]), 1),
                "delta_regret_TP_Th": round(d_reg, 1),
                "ProGFM_regret": round(float(reg_by_m["AlloyProGFM"][gi]), 1),
                "NoTh_regret": round(float(reg_by_m["AlloyProGFM_NoThermo"][gi]), 1),
                "routes": [
                    {
                        "process_sig": cp_graphs[i]["process_sig"],
                        "raw_process": cp_graphs[i]["raw_process_text"][:140],
                        "true_YS": round(g["y_ys"][k], 1),
                        "pred_TP": round(float(preds["TabPFN_v2"]["ys"][i]), 1),
                        "pred_TP_Th": round(float(preds["TabPFN_Thermo"]["ys"][i]), 1),
                        "pred_ProGFM": round(float(preds["AlloyProGFM"]["ys"][i]), 1),
                    }
                    for k, i in enumerate(g["idxs"])
                ],
            })
    verified_in_doa_cases.sort(key=lambda x: -x["delta_regret_TP_Th"])

    out = {
        "cohort_summary": {
            "n_records": N_cp,
            "n_dois": len({g["doi"] for g in cp_graphs}),
            "n_elsevier_dois": sum(1 for g in cp_graphs if g["doi"].lower().startswith("10.1016/")),
            "n_alloyproc_overlap": sum(1 for g in cp_graphs if g["doi"].lower() in alloyproc_dois),
            "n_unseen_compositions": sum(1 for g in cp_graphs if g["comp_group_key"] not in hist_gks),
            "n_in_doa": int(in_doa_arr.sum()),
            "n_out_doa": int((~in_doa_arr).sum()),
            "n_compressive_uts_masked": c_masked,
            "by_publisher": dict(Counter(g["publisher"] for g in cp_graphs).most_common()),
            "by_metal_class": dict(Counter(g["metal_class"] for g in cp_graphs).most_common()),
        },
        "cross_alloy_accuracy": cross_alloy,
        "cross_alloy_paired_doi_tests": cross_alloy_paired,
        "cross_alloy_in_vs_out_interactions": cross_alloy_interactions,
        "conformal_profgm_90pi": conformal_cp,
        "multiroute": {
            "n_groups": len(groups),
            "n_dois": len({g["doi"] for g in groups}),
            "n_in_doa_groups": int(grp_in_doa.sum()),
            "n_out_doa_groups": int((~grp_in_doa).sum()),
            "by_publisher": dict(Counter(g["publisher"] for g in groups).most_common()),
            "by_metal_class": dict(Counter(g["metal_class"] for g in groups).most_common()),
            "random_mean_regret_MPa": round(float(rand_reg.mean()), 2),
            "random_top1_hit_pct": round(100.0 * float(np.mean([g["random_exp_hit"] for g in groups])), 1),
            "model_table": mr_table,
            "win_loss_tie_TP_Th_vs_TP": wlt,
            "paired_doi_tests": mr_paired,
            "in_vs_out_doa_interactions": mr_interactions,
            "verified_in_doa_top_degraded": verified_in_doa_cases[:5],
            "verified_in_doa_top_improved": verified_in_doa_cases[-5:][::-1],
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_p = out_dir / "external_prospective_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== [SAVED] {out_p} in {out['elapsed_s']}s ===", flush=True)
    print(json.dumps({k: v for k, v in out.items() if k != "multiroute"}, indent=2))
    print("\n=== MULTI-ROUTE TABLE ===")
    print(json.dumps(out["multiroute"]["model_table"], indent=2))
    print("\n=== MULTI-ROUTE PAIRED & INTERACTIONS ===")
    print(json.dumps({"TP_Th_vs_TP": mr_paired["TP_Th_vs_TP"], "ProGFM_vs_NoTh": mr_paired["ProGFM_vs_NoTh"], "interactions": mr_interactions}, indent=2))


if __name__ == "__main__":
    main()
