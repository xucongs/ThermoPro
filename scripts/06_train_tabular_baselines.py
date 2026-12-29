#!/usr/bin/env python3
"""Train aligned MAE-loss CatBoost, LightGBM, TabPFN v2, and CQR conformal baselines."""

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
from pathlib import Path

warnings.filterwarnings("ignore")
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / ".pydeps"))
sys.path.insert(0, str(BASE_DIR / ".pydeps_v4"))
sys.path.insert(0, str(BASE_DIR / ".pydeps_tabpfn"))
sys.path.insert(0, str(BASE_DIR / "src"))

import numpy as np
import pandas as pd
import torch
from scipy import stats

from thermopro.metrics import evaluate_predictions
from run_task3_steel import fit_predict_gbdt
from run_v4_modern_baselines import fit_predict_matscibert_lgb
from run_v6_baselines_oof import (
    add_postclip,
    extract_thermonet_tabular_features,
    fit_predict_tabpfn_full_bag,
)
from run_v7_fair_baselines import (
    EXCL_4G,
    EXCL_RT,
    build_aligned_matrix,
    compute_tau_c0,
    eval_uncertainty,
    fit_conformal_catboost_ys,
    fit_conformal_tabpfn_ys,
    fit_predict_catboost_mae,
    fit_predict_lgb_mae,
    psi_soft,
)
from thermopro.batch_utils import split_train_val_by_group
from train_utils_v4 import train_classical_physics_baseline, train_crabnet_process


def run_cv_v8(name, folds, graphs, df_tab, X_full, X_al, X_comp, X_th, msb_emb, device, out_dir, fast_core=False):
    print(f"\n================ V8 FAIR BASELINES (CV): {name} ================", flush=True)
    all_te = [i for f in folds for i in f["test"]]
    i2p = {g: p for p, g in enumerate(all_te)}
    N = len(all_te)
    X_cb_th = np.concatenate([X_al, X_th], axis=1)
    methods = (
        ["CatBoost_MAE_Aligned", "LightGBM_MAE_Aligned", "TabPFN_v2_FullBag",
         "CatBoost_Plus_ThermoNet_v8", "TabPFN_Plus_ThermoNet_v8", "LightGBM_Plus_ThermoNet_v8"]
        if fast_core else
        ["Classical_Physics", "MatSciBERT_ProcText", "LightGBM_v8", "LightGBM_MAE_Aligned",
         "XGBoost_v8", "CatBoost_v8", "CatBoost_MAE_Aligned", "CrabNet_Process",
         "TabPFN_v2_FullBag", "CatBoost_Plus_ThermoNet_v8", "TabPFN_Plus_ThermoNet_v8", "LightGBM_Plus_ThermoNet_v8"]
    )
    oofs = {mn: {k: np.full(N, np.nan) for k in ("ys", "uts", "el")} for mn in methods}
    for mn in methods:
        t0 = time.time()
        for fi, f in enumerate(folds):
            tr, te = f["train"], f["test"]
            pos = [i2p[i] for i in te]
            if mn == "Classical_Physics":
                p = train_classical_physics_baseline(df_tab, graphs, tr, te, seed=42 + fi, device=device)
            elif mn == "MatSciBERT_ProcText":
                p = fit_predict_matscibert_lgb(X_comp, msb_emb, graphs, tr, te, seed=42 + fi)
            elif mn == "LightGBM_v8":
                p = fit_predict_gbdt("lightgbm", X_full, graphs, tr, te, seed=42 + fi)
            elif mn == "LightGBM_MAE_Aligned":
                p = fit_predict_lgb_mae(X_al, graphs, tr, te, seed=42 + fi)
            elif mn == "XGBoost_v8":
                p = fit_predict_gbdt("xgboost", X_full, graphs, tr, te, seed=42 + fi)
            elif mn == "CatBoost_v8":
                p = fit_predict_gbdt("catboost", X_full, graphs, tr, te, seed=42 + fi)
            elif mn == "CatBoost_MAE_Aligned":
                p = fit_predict_catboost_mae(X_al, graphs, tr, te, seed=42 + fi)
            elif mn == "CrabNet_Process":
                ps = [train_crabnet_process(graphs, X_full, tr, te, epochs=110, seed=42 + 10 * fi + s, device=device) for s in range(2)]
                p = {k: np.mean([x[k] for x in ps], axis=0) for k in ("ys", "uts", "el")}
            elif mn == "TabPFN_v2_FullBag":
                p = fit_predict_tabpfn_full_bag(X_al, graphs, tr, te, device=device, seed=42 + fi)
            elif mn == "CatBoost_Plus_ThermoNet_v8":
                p = fit_predict_catboost_mae(X_cb_th, graphs, tr, te, seed=42 + fi)
            elif mn == "TabPFN_Plus_ThermoNet_v8":
                p = fit_predict_tabpfn_full_bag(X_cb_th, graphs, tr, te, device=device, seed=42 + fi)
            elif mn == "LightGBM_Plus_ThermoNet_v8":
                p = fit_predict_lgb_mae(X_cb_th, graphs, tr, te, seed=42 + fi)
            for k in ("ys", "uts", "el"):
                oofs[mn][k][pos] = p[k]
        ev = evaluate_predictions(graphs, all_te, oofs[mn])
        print(f"  [{name:16s} | {mn:26s} | {time.time()-t0:5.1f}s] YS={ev['YS']['rmse']:5.1f} UTS={ev['UTS']['rmse']:5.1f} EL={ev['EL']['rmse']:4.2f} Viol={ev['physics_UTS_ge_YS']['violation_pct']:4.2f}%", flush=True)

    oofs["TabPFN_v2_PostClip"] = add_postclip(oofs["TabPFN_v2_FullBag"])
    res = {mn: evaluate_predictions(graphs, all_te, oof) for mn, oof in oofs.items()}
    npz_d = {"all_test_idx": np.array(all_te)}
    for mn, oof in oofs.items():
        for k in ("ys", "uts", "el"):
            npz_d[f"{mn}__{k}"] = oof[k]
    np.savez_compressed(out_dir / f"oof_baselines_v8_{name}.npz", **npz_d)
    (out_dir / f"baselines_v8_{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_split_v8(name, tr, te_dict, graphs, df_tab, X_full, X_al, X_rt, X_comp, X_th, msb_emb, device, out_dir, is_4d=False):
    print(f"\n================ V8 FAIR BASELINES (SPLIT): {name} (tr={len(tr)}) ================", flush=True)
    all_te = sorted({i for lst in te_dict.values() for i in lst})
    i2p = {g: p for p, g in enumerate(all_te)}
    X_al_th = np.concatenate([X_al, X_th], axis=1)

    preds = {
        "LightGBM_MAE_Aligned": fit_predict_lgb_mae(X_al, graphs, tr, all_te, seed=42),
        "CatBoost_MAE_Aligned": fit_predict_catboost_mae(X_al, graphs, tr, all_te, seed=42),
        "TabPFN_v2_FullBag": fit_predict_tabpfn_full_bag(X_al, graphs, tr, all_te, device=device, seed=42),
        "CatBoost_Plus_ThermoNet_v8": fit_predict_catboost_mae(X_al_th, graphs, tr, all_te, seed=42),
        "TabPFN_Plus_ThermoNet_v8": fit_predict_tabpfn_full_bag(X_al_th, graphs, tr, all_te, device=device, seed=42),
        "LightGBM_Plus_ThermoNet_v8": fit_predict_lgb_mae(X_al_th, graphs, tr, all_te, seed=42),
    }
    preds["TabPFN_v2_PostClip"] = add_postclip(preds["TabPFN_v2_FullBag"])

    if is_4d:
        tau_c0 = compute_tau_c0(X_th, tc_base=0.41, gamma=0.08)
        for use_c, tag in [(False, "RT_FixedTc043"), (True, "RT_CalphadTc0")]:
            p_tr = psi_soft(graphs, tr, tau_c0 if use_c else 0.43, beta=5.5)
            p_te = psi_soft(graphs, all_te, tau_c0 if use_c else 0.43, beta=5.5)
            pg, pg_wh = [], []
            ts = {i: pos for pos, i in enumerate(tr)}
            for i, g in enumerate(graphs):
                if i in ts:
                    ps_v = max(p_tr[ts[i]], 0.10)
                    gg = dict(g)
                    gg["y_ys"] = g["y_ys"] / ps_v if math.isfinite(g["y_ys"]) else float("nan")
                    gg["y_uts"] = g["y_uts"] / ps_v if math.isfinite(g["y_uts"]) else float("nan")
                    pg.append(gg)
                    gg2 = dict(gg)
                    gg2["y_uts"] = max(gg["y_uts"] - gg["y_ys"], 0.0) if (math.isfinite(gg["y_ys"]) and math.isfinite(gg["y_uts"])) else float("nan")
                    pg_wh.append(gg2)
                else:
                    pg.append(g)
                    pg_wh.append(g)
            p_cb = fit_predict_catboost_mae(X_rt, pg, tr, all_te, seed=42)
            p_tp = fit_predict_tabpfn_full_bag(X_rt, pg, tr, all_te, device=device, seed=42)
            preds[f"CatBoost_{tag}"] = add_postclip({"ys": p_cb["ys"] * p_te, "uts": p_cb["uts"] * p_te, "el": p_cb["el"]})
            preds[f"TabPFN_{tag}"] = add_postclip({"ys": p_tp["ys"] * p_te, "uts": p_tp["uts"] * p_te, "el": p_tp["el"]})
            if use_c:
                p_cb_wh = fit_predict_catboost_mae(X_rt, pg_wh, tr, all_te, seed=42)
                p_tp_wh = fit_predict_tabpfn_full_bag(X_rt, pg_wh, tr, all_te, device=device, seed=42)
                preds["CatBoost_RT_CalphadTc0_JointWH"] = {"ys": p_cb["ys"] * p_te, "uts": (p_cb["ys"] + np.clip(p_cb_wh["uts"], 0.0, None)) * p_te, "el": p_cb["el"]}
                preds["TabPFN_RT_CalphadTc0_JointWH"] = {"ys": p_tp["ys"] * p_te, "uts": (p_tp["ys"] + np.clip(p_tp_wh["uts"], 0.0, None)) * p_te, "el": p_tp["el"]}

        # Save BOTH summary JSON AND raw per-sample conformal NPZ for DOI-clustered Winkler CI & matched-coverage width!
        p_tr_c = psi_soft(graphs, tr, tau_c0, beta=5.5)
        p_te_c = psi_soft(graphs, all_te, tau_c0, beta=5.5)
        cqr_cb_soft = fit_conformal_catboost_ys(X_rt, graphs, tr, all_te, psi_tr=p_tr_c, psi_te=p_te_c, seed=42)
        cqr_tp_soft = fit_conformal_tabpfn_ys(X_rt, graphs, tr, all_te, device=device, psi_tr=p_tr_c, psi_te=p_te_c, seed=42)
        cqr_cb_raw = fit_conformal_catboost_ys(X_full, graphs, tr, all_te, seed=42)
        cqr_tp_raw = fit_conformal_tabpfn_ys(X_full, graphs, tr, all_te, device=device, seed=42)
        np.savez_compressed(
            out_dir / "oof_conformal_v8_4d.npz",
            all_test_idx=np.array(all_te),
            **{f"cb_soft__{k}": cqr_cb_soft[k] for k in ("ys", "lo", "hi", "std")},
            **{f"tp_soft__{k}": cqr_tp_soft[k] for k in ("ys", "lo", "hi", "std")},
            **{f"cb_raw__{k}": cqr_cb_raw[k] for k in ("ys", "lo", "hi", "std")},
            **{f"tp_raw__{k}": cqr_tp_raw[k] for k in ("ys", "lo", "hi", "std")},
        )
        conf_4d = {}
        for sk in ["unseen_ge450C", "unseen_in_tdb_ge450C", "seen_ge450C"]:
            if sk in te_dict and te_dict[sk]:
                pos = [i2p[i] for i in te_dict[sk]]
                yt = np.array([graphs[i]["y_ys"] for i in te_dict[sk]], dtype=float)
                conf_4d[sk] = {
                    "CQR_CatBoost_Raw": eval_uncertainty(yt, cqr_cb_raw["ys"][pos], cqr_cb_raw["lo"][pos], cqr_cb_raw["hi"][pos], cqr_cb_raw["std"][pos]),
                    "CQR_TabPFN_Raw": eval_uncertainty(yt, cqr_tp_raw["ys"][pos], cqr_tp_raw["lo"][pos], cqr_tp_raw["hi"][pos], cqr_tp_raw["std"][pos]),
                    "CQR_CatBoost_RT_CalphadTc0": eval_uncertainty(yt, cqr_cb_soft["ys"][pos], cqr_cb_soft["lo"][pos], cqr_cb_soft["hi"][pos], cqr_cb_soft["std"][pos]),
                    "CQR_TabPFN_RT_CalphadTc0": eval_uncertainty(yt, cqr_tp_soft["ys"][pos], cqr_tp_soft["lo"][pos], cqr_tp_soft["hi"][pos], cqr_tp_soft["std"][pos]),
                }
        (out_dir / "v8_conformal_4d_fair.json").write_text(json.dumps(conf_4d, indent=2), encoding="utf-8")

    npz_d = {"all_test_idx": np.array(all_te)}
    res = {}
    for mn, p in preds.items():
        for k in ("ys", "uts", "el"):
            npz_d[f"{mn}__{k}"] = p[k]
        res[mn] = {}
        for sk, slist in te_dict.items():
            if not slist:
                continue
            pos = [i2p[i] for i in slist]
            res[mn][sk] = evaluate_predictions(graphs, slist, {k: p[k][pos] for k in ("ys", "uts", "el")})
        fk = next(iter(res[mn]))
        ev = res[mn][fk]
        print(f"  [{name:26s}/{fk:14s}] {mn:26s} | YS={ev['YS']['rmse']:5.1f} UTS={ev['UTS']['rmse']:5.1f} EL={ev['EL']['rmse']:4.2f} Viol={ev['physics_UTS_ge_YS']['violation_pct']:4.2f}%", flush=True)

    np.savez_compressed(out_dir / f"oof_baselines_v8_{name}.npz", **npz_d)
    (out_dir / f"baselines_v8_{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_conformal_other_suites_v8(graphs, X_al, splits, device, out_dir):
    print("\n================ [V8 FAIR CONFORMAL] Non-4D Suites ================", flush=True)
    sp = splits["prospective_2025_2026_blind"]
    s4g_st = splits["suite_4g_clean_deconfounded"]["clean_steel_ex_maraging"]
    out = {}
    folds = splits["clean_multimetal_5fold"]
    all_te = [i for f in folds for i in f["test"]]
    i2p = {g: p for p, g in enumerate(all_te)}
    N = len(all_te)
    cb_m = {k: np.full(N, np.nan) for k in ("ys", "lo", "hi", "std")}
    tp_m = {k: np.full(N, np.nan) for k in ("ys", "lo", "hi", "std")}
    for fi, f in enumerate(folds):
        pos = [i2p[i] for i in f["test"]]
        c = fit_conformal_catboost_ys(X_al, graphs, f["train"], f["test"], seed=42 + fi)
        t = fit_conformal_tabpfn_ys(X_al, graphs, f["train"], f["test"], device=device, seed=42 + fi)
        for k in ("ys", "lo", "hi", "std"):
            cb_m[k][pos] = c[k]
            tp_m[k][pos] = t[k]
    yt_mm = np.array([graphs[i]["y_ys"] for i in all_te], dtype=float)
    out["clean_multimetal_5fold"] = {
        "CQR_CatBoost_Aligned": eval_uncertainty(yt_mm, cb_m["ys"], cb_m["lo"], cb_m["hi"], cb_m["std"]),
        "CQR_TabPFN_Aligned": eval_uncertainty(yt_mm, tp_m["ys"], tp_m["lo"], tp_m["hi"], tp_m["std"]),
    }
    np.savez_compressed(
        out_dir / "oof_conformal_v8_multimetal.npz", all_test_idx=np.array(all_te),
        **{f"cb__{k}": cb_m[k] for k in ("ys", "lo", "hi", "std")},
        **{f"tp__{k}": tp_m[k] for k in ("ys", "lo", "hi", "std")},
    )

    for tag, lb, tr, te in [
        ("prosp2526", "prospective_2526/all_2526", sp["train_clean_hist_le2024"], sp["test_prosp_2526_all"]),
        ("4g_steel", "4g_clean_steel_ex_maraging/all_ge3", s4g_st["train_le2_steps"], s4g_st["test_ge3_steps_all"]),
    ]:
        yt = np.array([graphs[i]["y_ys"] for i in te], dtype=float)
        cb = fit_conformal_catboost_ys(X_al, graphs, tr, te, seed=42)
        tp = fit_conformal_tabpfn_ys(X_al, graphs, tr, te, device=device, seed=42)
        out[lb] = {
            "CQR_CatBoost_Aligned": eval_uncertainty(yt, cb["ys"], cb["lo"], cb["hi"], cb["std"]),
            "CQR_TabPFN_Aligned": eval_uncertainty(yt, tp["ys"], tp["lo"], tp["hi"], tp["std"]),
        }
        np.savez_compressed(
            out_dir / f"oof_conformal_v8_{tag}.npz", all_test_idx=np.array(te),
            **{f"cb__{k}": cb[k] for k in ("ys", "lo", "hi", "std")},
            **{f"tp__{k}": tp[k] for k in ("ys", "lo", "hi", "std")},
        )
    (out_dir / "v8_conformal_non4d_fair.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--thermo-ckpt", default=str(BASE_DIR / "checkpoints/thermonet_v7_production.pt"))
    ap.add_argument("--data-dir", default=str(BASE_DIR / "data/alloyproc"))
    ap.add_argument("--out-dir", default=str(BASE_DIR / "results"))
    ap.add_argument("--tag", default="v8")
    args = ap.parse_args()

    d_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag

    graphs = torch.load(d_dir / f"dataset_graphs_{tag}.pt", weights_only=False)
    df_tab = pd.read_csv(d_dir / f"tabular_features_{tag}.csv")
    meta = json.loads((d_dir / f"feature_metadata_{tag}.json").read_text(encoding="utf-8"))
    splits = json.loads((d_dir / f"splits_{tag}.json").read_text(encoding="utf-8"))
    msb_emb = np.load(d_dir / f"matscibert_proc_emb_{tag}.npy")

    X_full = df_tab[meta["feature_cols"]].to_numpy(dtype=np.float32)
    X_al, _ = build_aligned_matrix(df_tab, meta["feature_cols"], EXCL_4G)
    X_rt, _ = build_aligned_matrix(df_tab, meta["feature_cols"], EXCL_RT)
    X_comp = df_tab[meta["comp_only_cols"]].to_numpy(dtype=np.float32)
    X_th = extract_thermonet_tabular_features(graphs, meta, args.thermo_ckpt, device=args.device)

    wanted = set(args.suite.split(",")) if args.suite != "all" else {
        "clean_multimetal", "strict_doi_comp", "clean_steel", "clean_hea", "suite_4g", "suite_4d", "prospective_2526", "conformal"
    }
    if "clean_multimetal" in wanted:
        run_cv_v8("clean_multimetal", splits["clean_multimetal_5fold"], graphs, df_tab, X_full, X_al, X_comp, X_th, msb_emb, args.device, out_dir, fast_core=True)
    if "strict_doi_comp" in wanted:
        run_cv_v8("strict_doi_comp", splits["strict_doi_comp_5fold"], graphs, df_tab, X_full, X_al, X_comp, X_th, msb_emb, args.device, out_dir, fast_core=True)
    if "clean_steel" in wanted:
        run_cv_v8("clean_steel", splits["clean_steel_5fold"], graphs, df_tab, X_full, X_al, X_comp, X_th, msb_emb, args.device, out_dir, fast_core=True)
    if "clean_hea" in wanted:
        run_cv_v8("clean_hea", splits["clean_hea_5fold"], graphs, df_tab, X_full, X_al, X_comp, X_th, msb_emb, args.device, out_dir, fast_core=True)
    if "clean_lofo" in wanted:
        folds = [{"train": v["train"], "test": v["test"], "family": k} for k, v in splits["clean_lofo_multimetal"].items()]
        run_cv_v8("clean_lofo", folds, graphs, df_tab, X_full, X_al, X_comp, X_th, msb_emb, args.device, out_dir, fast_core=True)
    if "suite_4g" in wanted:
        for sub_k, sub_v in splits["suite_4g_clean_deconfounded"].items():
            run_split_v8(
                f"4g_{sub_k}", sub_v["train_le2_steps"],
                {
                    "all_ge3": sub_v["test_ge3_steps_all"],
                    "unseen_ge3": sub_v["test_ge3_steps_unseen_groups"],
                    "strict_doi_comp_ge3": sub_v["test_ge3_steps_strict_doi_comp"],
                },
                graphs, df_tab, X_full, X_al, X_rt, X_comp, X_th, msb_emb, args.device, out_dir,
            )
    if "suite_4d" in wanted:
        s4d = splits["suite_4d_unseen_highT"]
        run_split_v8(
            "4d_unseen_highT", s4d["train_le350C_no_unseen_gks"],
            {
                "unseen_ge450C": s4d["test_unseen_comp_ge450C"], "unseen_ge600C": s4d["test_unseen_comp_ge600C"],
                "seen_ge450C": s4d["test_seen_comp_ge450C"], "seen_ge600C": s4d["test_seen_comp_ge600C"],
                "unseen_in_tdb_ge450C": s4d["test_unseen_in_tdb_ge450C"], "seen_in_tdb_ge450C": s4d["test_seen_in_tdb_ge450C"],
            },
            graphs, df_tab, X_full, X_al, X_rt, X_comp, X_th, msb_emb, args.device, out_dir, is_4d=True,
        )
    if "prospective_2526" in wanted:
        sp = splits["prospective_2025_2026_blind"]
        run_split_v8(
            "prospective_2526", sp["train_clean_hist_le2024"],
            {
                "all_2526": sp["test_prosp_2526_all"], "unseen_2526": sp["test_prosp_2526_unseen"],
                "in_tdb_2526": sp["test_prosp_2526_in_tdb"], "out_tdb_2526": sp["test_prosp_2526_out_tdb"],
            },
            graphs, df_tab, X_full, X_al, X_rt, X_comp, X_th, msb_emb, args.device, out_dir,
        )
    if "conformal" in wanted:
        run_conformal_other_suites_v8(graphs, X_al, splits, args.device, out_dir)


if __name__ == "__main__":
    main()
