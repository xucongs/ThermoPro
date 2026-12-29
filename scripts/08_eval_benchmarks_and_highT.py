#!/usr/bin/env python3
"""Evaluate elevated-temperature splits, conformal calibration, and route-selection tail risk."""

import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
import math
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
import torch

try:
    import sklearn  # noqa: F401
except Exception:
    _sk = types.ModuleType("sklearn")
    _sk_ms = types.ModuleType("sklearn.model_selection")
    _sk_ms.StratifiedGroupKFold = object
    _sk_ms.GroupKFold = object
    sys.modules["sklearn"] = _sk
    sys.modules["sklearn.model_selection"] = _sk_ms

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

import analyze_v8_discovery as av8
from analyze_v8_discovery import _doi_clusters, doi_bootstrap_rmse_diff, load_aligned_preds
from build_dataset import load_physics_tables
from thermopro.models import ThermoNet_v6
from extract_materials_physics_cache import eval_thermonet_comps


def recompute_true_highT_and_conformal(graphs, splits, out_dir: Path, ckpt_path: Path):
    s4d = splits["suite_4d_unseen_highT"]
    tr_idx = s4d["train_le350C_no_unseen_gks"]
    train_gks = {graphs[int(i)]["comp_group_key"] for i in tr_idx}

    orig_unseen_450 = s4d["test_unseen_comp_ge450C"]
    orig_seen_450 = s4d["test_seen_comp_ge450C"]
    all_450 = sorted(set(orig_unseen_450) | set(orig_seen_450))

    true_seen_450 = [i for i in all_450 if graphs[i]["comp_group_key"] in train_gks]
    true_unseen_450 = [i for i in all_450 if graphs[i]["comp_group_key"] not in train_gks]
    misassigned = [i for i in orig_seen_450 if graphs[i]["comp_group_key"] not in train_gks]
    assert len(misassigned) == 0, f"V11 must have 0 misassigned high-T seen records, got {len(misassigned)}"

    sub_map = {
        "true_unseen_ge450C": true_unseen_450,
        "true_unseen_ge600C": [i for i in true_unseen_450 if float(graphs[i]["test_temp_C"]) >= 600.0],
        "true_unseen_in_tdb_ge450C": [i for i in true_unseen_450 if bool(graphs[i]["in_assessed_tdb_domain"])],
        "true_seen_ge450C": true_seen_450,
        "true_seen_ge600C": [i for i in true_seen_450 if float(graphs[i]["test_temp_C"]) >= 600.0],
        "true_seen_in_tdb_ge450C": [i for i in true_seen_450 if bool(graphs[i]["in_assessed_tdb_domain"])],
    }

    preds = load_aligned_preds("4d_unseen_highT", all_450, graphs)
    z_ng = np.load(out_dir / "oof_v8_4d_unseen_highT_nogate_abl.npz")
    m_ng = {int(g): p for p, g in enumerate(z_ng["all_test_idx"])}
    preds["ProGFM_NoGate"] = {k: z_ng[k][[m_ng[i] for i in all_450]] for k in ("ys", "uts", "el")}
    i2p = {gi: pos for pos, gi in enumerate(all_450)}

    models_4d = [
        "CatBoost_MAE_Aligned", "TabPFN_v2_FullBag",
        "CatBoost_RT_FixedTc043", "CatBoost_RT_CalphadTc0", "CatBoost_RT_CalphadTc0_JointWH",
        "TabPFN_RT_FixedTc043", "TabPFN_RT_CalphadTc0", "TabPFN_RT_CalphadTc0_JointWH",
        "ProGFM_NoGate", "ProGFM", "Dual50_Phys",
    ]

    highT_res = {}
    for sk, sl in sub_map.items():
        pos = [i2p[i] for i in sl]
        yt_ys = np.array([graphs[i]["y_ys"] for i in sl], dtype=float)
        yt_uts = np.array([graphs[i]["y_uts"] for i in sl], dtype=float)
        yt_uts_strictT = np.array([graphs[i]["y_uts"] if graphs[i]["test_mode"] == "T" else np.nan for i in sl], dtype=float)
        dois_ys = len({(graphs[i].get("doi") or "").lower().strip() for i in sl if np.isfinite(graphs[i]["y_ys"])})
        dois_uts = len({(graphs[i].get("doi") or "").lower().strip() for i in sl if np.isfinite(graphs[i]["y_uts"])})
        row = {
            "n_YS": int(np.isfinite(yt_ys).sum()), "n_DOIs_YS": dois_ys,
            "n_UTS_pure_tensile": int(np.isfinite(yt_uts).sum()), "n_DOIs_UTS": dois_uts,
            "n_UTS_strict_T_only": int(np.isfinite(yt_uts_strictT).sum()),
            "models": {},
        }
        for mn in models_4d:
            my = np.isfinite(yt_ys) & np.isfinite(preds[mn]["ys"][pos])
            mu = np.isfinite(yt_uts) & np.isfinite(preds[mn]["uts"][pos])
            row["models"][mn] = {
                "YS_rmse": round(float(np.sqrt(np.mean((preds[mn]["ys"][pos][my] - yt_ys[my]) ** 2))), 2),
                "UTS_rmse": round(float(np.sqrt(np.mean((preds[mn]["uts"][pos][mu] - yt_uts[mu]) ** 2))), 2),
            }
        cand_sa = [m for m in models_4d if m != "Dual50_Phys"]
        best_ys = min(cand_sa, key=lambda m: row["models"][m]["YS_rmse"])
        best_uts = min(cand_sa, key=lambda m: row["models"][m]["UTS_rmse"])
        row["best_standalone_YS"] = {"model": best_ys, "rmse": row["models"][best_ys]["YS_rmse"]}
        row["best_standalone_UTS"] = {"model": best_uts, "rmse": row["models"][best_uts]["UTS_rmse"]}
        row["paired_YS_vs"] = {}
        row["paired_UTS_vs"] = {}
        for bm in ("CatBoost_RT_FixedTc043", "CatBoost_RT_CalphadTc0", "CatBoost_RT_CalphadTc0_JointWH",
                   "TabPFN_RT_FixedTc043", "TabPFN_RT_CalphadTc0", "TabPFN_RT_CalphadTc0_JointWH"):
            row["paired_YS_vs"][bm] = doi_bootstrap_rmse_diff(graphs, sl, yt_ys, preds["ProGFM"]["ys"][pos], preds[bm]["ys"][pos])
            row["paired_UTS_vs"][bm] = doi_bootstrap_rmse_diff(graphs, sl, yt_uts, preds["ProGFM"]["uts"][pos], preds[bm]["uts"][pos])
        highT_res[sk] = row

    # Conformal DOI Audit across ALL 7 regimes
    conformal_res = {}
    def audit_conf(label, slist, p_lo, p_hi, p_ys, p_std, cb_lo, cb_hi, cb_ys, cb_std, tp_lo, tp_hi, tp_ys, tp_std):
        yt = np.array([graphs[i]["y_ys"] for i in slist], dtype=float)
        m = np.isfinite(yt) & np.isfinite(p_lo) & np.isfinite(cb_lo) & np.isfinite(tp_lo)
        sl = [slist[i] for i in range(len(slist)) if m[i]]
        yt = yt[m]
        def wk_v(lo, hi):
            return (hi - lo) + 20.0 * np.maximum(lo - yt, 0.0) + 20.0 * np.maximum(yt - hi, 0.0)
        def sum1(lo, hi, yp, st):
            lo, hi, yp, st = lo[m], hi[m], yp[m], st[m]
            cov = float(100.0 * np.mean((yt >= lo) & (yt <= hi)))
            w = float(np.mean(hi - lo))
            wk = wk_v(lo, hi)
            rho, _ = stats.spearmanr(st, np.abs(yt - yp))
            return {"cov_pct": round(cov, 1), "raw_width_MPa": round(w, 0), "winkler_90": round(float(wk.mean()), 0),
                    "spearman_rho": round(float(rho), 3) if np.isfinite(rho) else 0.0}, wk, lo, hi
        p_s, p_wk, _, _ = sum1(p_lo, p_hi, p_ys, p_std)
        cb_s, cb_wk, cb_l, cb_h = sum1(cb_lo, cb_hi, cb_ys, cb_std)
        tp_s, tp_wk, tp_l, tp_h = sum1(tp_lo, tp_hi, tp_ys, tp_std)

        def posthoc_mc_w(lo, hi, tgt):
            mid = 0.5 * (lo + hi); hw = np.maximum(0.5 * (hi - lo), 1.0)
            sc = float(np.quantile(np.abs(yt - mid) / hw, min(max(tgt, 0.05), 0.999)))
            return round(float(np.mean(2.0 * hw * sc)), 0)
        tgt = p_s["cov_pct"] / 100.0
        cb_s["posthoc_matched_cov_width_MPa"] = posthoc_mc_w(cb_l, cb_h, tgt)
        tp_s["posthoc_matched_cov_width_MPa"] = posthoc_mc_w(tp_l, tp_h, tgt)

        clusters = _doi_clusters(graphs, sl); K = len(clusters)
        rng = np.random.RandomState(42)
        wmat = rng.multinomial(K, np.full(K, 1.0 / K), size=5000).astype(float)
        denom = np.maximum(wmat @ np.array([len(c) for c in clusters], dtype=float), 1.0)
        def bdiff(wa, wb):
            ca = np.array([wa[c].sum() for c in clusters]); cb = np.array([wb[c].sum() for c in clusters])
            diffs = (wmat @ (ca - cb)) / denom
            p = float(2.0 * min(np.mean(diffs >= 0.0), np.mean(diffs <= 0.0)))
            return {"delta_winkler": round(float(wa.mean() - wb.mean()), 1),
                    "ci95": [round(float(x), 1) for x in np.percentile(diffs, [2.5, 97.5])],
                    "p_doi": round(min(max(p, 1.0 / 5001), 1.0), 5)}
        conformal_res[label] = {
            "n": len(sl), "n_dois": K,
            "AlloyProGFM": p_s, "CQR_CatBoost": cb_s, "CQR_TabPFN": tp_s,
            "ProGFM_vs_CQR_CB_winkler": bdiff(p_wk, cb_wk),
            "ProGFM_vs_CQR_TP_winkler": bdiff(p_wk, tp_wk),
        }

    zc4 = np.load(out_dir / "oof_conformal_v8_4d.npz")
    zp4 = np.load(out_dir / "oof_thermopro_highT.npz")
    mc4 = {int(g): p for p, g in enumerate(zc4["all_test_idx"])}
    mp4 = {int(g): p for p, g in enumerate(zp4["all_test_idx"])}
    for sk in ("true_unseen_ge450C", "true_unseen_in_tdb_ge450C", "true_seen_ge450C"):
        sl = sub_map[sk]
        pc = [mc4[i] for i in sl]; pp = [mp4[i] for i in sl]
        audit_conf(f"4d/{sk}", sl,
                   zp4["ys_pi90_lo"][pp], zp4["ys_pi90_hi"][pp], zp4["ys"][pp], zp4["ys_std"][pp],
                   zc4["cb_soft__lo"][pc], zc4["cb_soft__hi"][pc], zc4["cb_soft__ys"][pc], zc4["cb_soft__std"][pc],
                   zc4["tp_soft__lo"][pc], zc4["tp_soft__hi"][pc], zc4["tp_soft__ys"][pc], zc4["tp_soft__std"][pc])

    for tag, lbl, sp_tag, subset_idx in [
        ("multimetal", "clean_multimetal_5fold", "clean_multimetal", None),
        ("prosp2526", "prospective_2526/all_2526", "prospective_2526", None),
        ("4g_steel", "4g_clean_steel_ex_maraging/all_ge3", "4g_clean_steel_ex_maraging", None),
        ("4g_steel", "4g_clean_steel_ex_maraging/strict_doi_comp_ge3", "4g_clean_steel_ex_maraging",
         set(splits["suite_4g_clean_deconfounded"]["clean_steel_ex_maraging"]["test_ge3_steps_strict_doi_comp"])),
    ]:
        zc = np.load(out_dir / f"oof_conformal_v8_{tag}.npz")
        zp = np.load(out_dir / f"oof_v8_{sp_tag}.npz")
        sl_raw = zc["all_test_idx"].tolist()
        keep_p = [k for k, gi in enumerate(sl_raw) if subset_idx is None or gi in subset_idx]
        sl = [sl_raw[k] for k in keep_p]
        mp = {int(g): p for p, g in enumerate(zp["all_test_idx"])}
        pp = [mp[i] for i in sl]
        audit_conf(lbl, sl,
                   zp["ys_pi90_lo"][pp], zp["ys_pi90_hi"][pp], zp["ys"][pp], zp["ys_std"][pp],
                   zc["cb__lo"][keep_p], zc["cb__hi"][keep_p], zc["cb__ys"][keep_p], zc["cb__std"][keep_p],
                   zc["tp__lo"][keep_p], zc["tp__hi"][keep_p], zc["tp__ys"][keep_p], zc["tp__std"][keep_p])

    # 20-point (beta, gamma) sensitivity sweep using V11 ThermoNet
    miedema_pair, el_props = load_physics_tables(BASE_DIR / "data/raw")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    g0 = graphs[0]
    tn = ThermoNet_v6(int(g0["comp_x"].shape[-1]), int(g0["comp_edge_attr"].shape[-1]), int(g0["global_comp"].shape[-1]),
                      d_model=224, n_comp_layers=4, n_thermo_layers=2, n_heads=8, dropout=0.0)
    tn.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck, strict=True)
    tn.eval()

    b4d = np.load(out_dir / "oof_baselines_highT.npz")
    idx_all = b4d["all_test_idx"]; ib = {int(g): p for p, g in enumerate(idx_all)}
    T_K = np.array([float(graphs[int(g)]["test_temp_C"]) + 273.15 for g in idx_all])
    Tm_K = np.array([max(float(graphs[int(g)].get("T_m_K", 1700.0)), 600.0) for g in idx_all])
    tau = np.maximum(0.0, T_K / Tm_K - 298.15 / Tm_K)
    def psi_fn(b, tc): return (1.0 + np.exp(-b * tc)) / (1.0 + np.exp(b * (tau - tc)))
    uniq = {}
    for gi in idx_all:
        gk = graphs[int(gi)]["comp_group_key"]
        if gk not in uniq:
            uniq[gk] = graphs[int(gi)]["comp_at"]
    gks = list(uniq.keys())
    _, _, crits = eval_thermonet_comps(tn, [uniq[k] for k in gks], np.array([600.0, 1200.0], dtype=np.float32), miedema_pair, el_props)
    gk_term = {k: float(np.clip(cr[4], 0, 1) * np.clip(max(cr[2], 300.0) / max(cr[0], 600.0), 0, 1)) for k, cr in zip(gks, crits)}
    psv = np.array([gk_term[graphs[int(gi)]["comp_group_key"]] for gi in idx_all])
    rt_base = b4d["TabPFN_RT_CalphadTc0__ys"] / np.maximum(psi_fn(5.5, np.clip(0.41 + 0.08 * psv, 0.38, 0.50)), 1e-4)
    p_un = [ib[i] for i in true_unseen_450]; p_se = [ib[i] for i in true_seen_450]
    y_un = np.array([graphs[i]["y_ys"] for i in true_unseen_450]); y_se = np.array([graphs[i]["y_ys"] for i in true_seen_450])
    sweep_rows = []
    for b in [3.5, 4.5, 5.5, 6.5, 7.5]:
        for g in [0.0, 0.04, 0.08, 0.12]:
            yp = rt_base * psi_fn(b, np.clip(0.41 + g * psv, 0.38, 0.50))
            mu = np.isfinite(y_un) & np.isfinite(yp[p_un])
            ms = np.isfinite(y_se) & np.isfinite(yp[p_se])
            sweep_rows.append({
                "beta": b, "gamma": g,
                "true_unseen_ge450C": round(float(np.sqrt(np.mean((yp[p_un][mu] - y_un[mu]) ** 2))), 2),
                "true_seen_ge450C": round(float(np.sqrt(np.mean((yp[p_se][ms] - y_se[ms]) ** 2))), 2),
            })

    return {
        "n_misassigned_moved_to_unseen": 0,
        "highT_true_splits": highT_res,
        "conformal_true_splits": conformal_res,
        "sweep_true_splits": sweep_rows,
    }


def analyze_multiroute_tail_risk(graphs, splits):
    prosp_idx = splits["prospective_2025_2026_blind"]["test_prosp_2526_all"]
    preds = load_aligned_preds("prospective_2526", prosp_idx, graphs)
    i2p = {gi: pos for pos, gi in enumerate(prosp_idx)}

    def build_groups(exact_mode=False, tensile_only=False):
        groups = defaultdict(list)
        for gi in prosp_idx:
            g = graphs[gi]
            if not math.isfinite(g["y_ys"]):
                continue
            if tensile_only and str(g["test_mode"]) != "T":
                continue
            if exact_mode:
                ckey = tuple(sorted((k, round(float(v), 6)) for k, v in g["comp_at"].items() if float(v) > 0))
                tkey = round(float(g["test_temp_C"]), 2)
            else:
                ckey = tuple(sorted((k, round(float(v), 3)) for k, v in g["comp_at"].items() if float(v) >= 0.001))
                tkey = round(float(g["test_temp_C"]), 0)
            groups[((g.get("doi") or "").lower().strip(), ckey, tkey, str(g["test_mode"]))].append(gi)
        out = []
        for key, glist in groups.items():
            by_sig = defaultdict(list)
            for gi in glist:
                by_sig[graphs[gi]["process_sig"]].append(gi)
            if len(by_sig) >= 2:
                out.append({
                    "doi": key[0], "mode": key[3], "temp_C": key[2],
                    "alloy_name": graphs[glist[0]].get("alloy_name", ""),
                    "metal_class": graphs[glist[0]]["metal_class"],
                    "in_doa": bool(graphs[glist[0]]["in_assessed_tdb_domain"]),
                    "routes": list(by_sig.values()),
                })
        return out

    mr_all = build_groups(exact_mode=False, tensile_only=False)
    mr_T = build_groups(exact_mode=False, tensile_only=True)
    mr_ex = build_groups(exact_mode=True, tensile_only=False)

    models = [
        "ProGFM", "ProGFM_NoThermo", "Dual50",
        "TabPFN_v2_FullBag", "TabPFN_Plus_ThermoNet_v8",
        "CatBoost_MAE_Aligned", "CatBoost_Plus_ThermoNet_v8",
        "LightGBM_MAE_Aligned", "LightGBM_Plus_ThermoNet_v8",
    ]
    models = [m for m in models if m in preds]

    def eval_regrets(grps):
        reg_by_m = {}
        rand_r = []
        for gr in grps:
            yt = np.array([np.mean([graphs[i]["y_ys"] for i in r]) for r in gr["routes"]])
            rand_r.append(float(yt.max() - yt.mean()))
        rand_r = np.array(rand_r)
        for mn in models:
            yp_all = preds[mn]["ys"]
            regs = []
            for gr in grps:
                yt = np.array([np.mean([graphs[i]["y_ys"] for i in r]) for r in gr["routes"]])
                yp = np.array([np.mean([yp_all[i2p[i]] for i in r]) for r in gr["routes"]])
                regs.append(float(yt.max() - yt[int(np.argmax(yp))]))
            reg_by_m[mn] = np.array(regs)
        return rand_r, reg_by_m

    rand_all, reg_all = eval_regrets(mr_all)
    _, reg_T = eval_regrets(mr_T)
    _, reg_ex = eval_regrets(mr_ex)

    taus = list(range(0, 520, 20))
    exceedance = {"tau_MPa": taus}
    rand_exc = []
    for tau in taus:
        ps = []
        for gr in mr_all:
            yt = np.array([np.mean([graphs[i]["y_ys"] for i in r]) for r in gr["routes"]])
            ps.append(float(np.mean((yt.max() - yt) >= tau)))
        rand_exc.append(round(100.0 * float(np.mean(ps)), 2))
    exceedance["Random"] = rand_exc
    for mn in models:
        arr = reg_all[mn]
        exceedance[mn] = [round(100.0 * float(np.mean(arr >= tau)), 2) for tau in taus]

    def tail_summary(arr):
        s = np.sort(arr); n = len(s)
        k10 = max(1, int(round(0.10 * n))); k05 = max(1, int(round(0.05 * n)))
        return {
            "mean": round(float(arr.mean()), 2),
            "median": round(float(np.median(arr)), 2),
            "p75": round(float(np.percentile(arr, 75)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "cvar_top10_MPa": round(float(s[-k10:].mean()), 2),
            "cvar_top5_MPa": round(float(s[-k05:].mean()), 2),
            "n_ge150": int(np.sum(arr >= 150.0)),
            "n_ge200": int(np.sum(arr >= 200.0)),
            "n_ge300": int(np.sum(arr >= 300.0)),
            "pct_ge300": round(100.0 * float(np.mean(arr >= 300.0)), 2),
        }

    tail_table = {mn: tail_summary(reg_all[mn]) for mn in models}

    def boot_diff(grps, r_a, r_b, n_boot=5000):
        by_d = defaultdict(list)
        for idx_g, gr in enumerate(grps):
            by_d[gr["doi"]].append(idx_g)
        cls = [np.array(v) for v in by_d.values()]; K = len(cls)
        rng = np.random.RandomState(42)
        w = rng.multinomial(K, np.full(K, 1.0 / K), size=n_boot).astype(float)
        ca = np.array([r_a[c].sum() for c in cls]); cb = np.array([r_b[c].sum() for c in cls])
        cn = np.array([len(c) for c in cls], dtype=float)
        diffs = (w @ (ca - cb)) / np.maximum(w @ cn, 1.0)
        p = float(2.0 * min(np.mean(diffs >= 0.0), np.mean(diffs <= 0.0)))
        return {
            "n_groups": len(grps), "n_dois": K,
            "mean_a": round(float(r_a.mean()), 2), "mean_b": round(float(r_b.mean()), 2),
            "delta": round(float(r_a.mean() - r_b.mean()), 2),
            "ci95": [round(float(x), 2) for x in np.percentile(diffs, [2.5, 97.5])],
            "p_doi": round(min(max(p, 1.0 / (n_boot + 1)), 1.0), 5),
        }

    by_d_net = defaultdict(list)
    d_tp = reg_all["TabPFN_Plus_ThermoNet_v8"] - reg_all["TabPFN_v2_FullBag"]
    for idx_g, gr in enumerate(mr_all):
        by_d_net[gr["doi"]].append(float(d_tp[idx_g]))
    doi_items = sorted([(d, sum(v), len(v)) for d, v in by_d_net.items()], key=lambda x: x[1])
    K_tot = len(doi_items)
    sym_trim = {}
    for frac_name, frac in [("sym_trim_top_bot_1pct", 0.01), ("sym_trim_top_bot_2p5pct", 0.025), ("sym_trim_top_bot_5pct", 0.05)]:
        k_drop = max(1, int(round(frac * K_tot)))
        kept_dois = {x[0] for x in doi_items[k_drop:-k_drop]}
        sub_pos = [i for i, gr in enumerate(mr_all) if gr["doi"] in kept_dois]
        sub_grps = [mr_all[i] for i in sub_pos]
        sym_trim[f"{frac_name}_{k_drop}DOIs"] = boot_diff(sub_grps, reg_all["TabPFN_Plus_ThermoNet_v8"][sub_pos], reg_all["TabPFN_v2_FullBag"][sub_pos])

    tail_tests = {}
    for thr in (150.0, 200.0, 300.0):
        ia = (reg_all["TabPFN_Plus_ThermoNet_v8"] >= thr).astype(float) * 100.0
        ib = (reg_all["TabPFN_v2_FullBag"] >= thr).astype(float) * 100.0
        tail_tests[f"prob_ge{int(thr)}MPa_pct"] = boot_diff(mr_all, ia, ib)
    rng = np.random.RandomState(42)
    by_d = defaultdict(list)
    for idx_g, gr in enumerate(mr_all):
        by_d[gr["doi"]].append(idx_g)
    cls_list = list(by_d.values()); K = len(cls_list)
    cvar10_diffs = []
    for _ in range(3000):
        pick = rng.randint(0, K, size=K)
        idxs_b = [i for c_i in pick for i in cls_list[c_i]]
        ra = np.sort(reg_all["TabPFN_Plus_ThermoNet_v8"][idxs_b])
        rb = np.sort(reg_all["TabPFN_v2_FullBag"][idxs_b])
        k10 = max(1, int(round(0.10 * len(ra))))
        cvar10_diffs.append(float(ra[-k10:].mean() - rb[-k10:].mean()))
    cvar10_diffs = np.array(cvar10_diffs)
    p_cv10 = float(2.0 * min(np.mean(cvar10_diffs >= 0), np.mean(cvar10_diffs <= 0)))
    tail_tests["cvar_top10_diff_MPa"] = {
        "cvar10_TP_Th": tail_table["TabPFN_Plus_ThermoNet_v8"]["cvar_top10_MPa"],
        "cvar10_TP": tail_table["TabPFN_v2_FullBag"]["cvar_top10_MPa"],
        "delta": round(tail_table["TabPFN_Plus_ThermoNet_v8"]["cvar_top10_MPa"] - tail_table["TabPFN_v2_FullBag"]["cvar_top10_MPa"], 2),
        "ci95": [round(float(x), 2) for x in np.percentile(cvar10_diffs, [2.5, 97.5])],
        "p_doi": round(min(max(p_cv10, 1.0 / 3001), 1.0), 5),
    }

    by_mc = {}
    for mc in ("steel", "hea", "aluminum", "nickel_superalloy", "titanium", "other_metal"):
        pos = [i for i, gr in enumerate(mr_all) if gr["metal_class"] == mc]
        if len(pos) < 5:
            continue
        sub_g = [mr_all[i] for i in pos]
        by_mc[mc] = {
            "n_groups": len(pos),
            "ProGFM_regret": round(float(reg_all["ProGFM"][pos].mean()), 2),
            "ProGFM_NoTh_regret": round(float(reg_all["ProGFM_NoThermo"][pos].mean()), 2),
            "TP_Th_vs_TP": boot_diff(sub_g, reg_all["TabPFN_Plus_ThermoNet_v8"][pos], reg_all["TabPFN_v2_FullBag"][pos]),
        }

    cases = []
    for idx_g, gr in enumerate(mr_all):
        dt = float(reg_all["TabPFN_Plus_ThermoNet_v8"][idx_g] - reg_all["TabPFN_v2_FullBag"][idx_g])
        if abs(dt) < 60.0:
            continue
        r_info = []
        for r in gr["routes"]:
            g0 = graphs[r[0]]
            r_info.append({
                "process_sig": g0["process_sig"],
                "raw_process": g0.get("raw_process_text", "")[:140],
                "true_YS": round(float(np.mean([graphs[i]["y_ys"] for i in r])), 1),
                "TP_pred": round(float(np.mean([preds["TabPFN_v2_FullBag"]["ys"][i2p[i]] for i in r])), 1),
                "TP_Th_pred": round(float(np.mean([preds["TabPFN_Plus_ThermoNet_v8"]["ys"][i2p[i]] for i in r])), 1),
                "ProGFM_pred": round(float(np.mean([preds["ProGFM"]["ys"][i2p[i]] for i in r])), 1),
            })
        cases.append({
            "doi": gr["doi"], "alloy": gr["alloy_name"], "metal_class": gr["metal_class"],
            "in_doa": gr["in_doa"], "temp_C": gr["temp_C"], "mode": gr["mode"],
            "TP_regret": round(float(reg_all["TabPFN_v2_FullBag"][idx_g]), 1),
            "TP_Th_regret": round(float(reg_all["TabPFN_Plus_ThermoNet_v8"][idx_g]), 1),
            "delta_regret": round(dt, 1),
            "routes": r_info,
        })
    cases.sort(key=lambda x: x["delta_regret"])

    return {
        "n_groups": len(mr_all),
        "n_groups_tensile": len(mr_T),
        "n_groups_exact": len(mr_ex),
        "exceedance_curve": exceedance,
        "tail_table": tail_table,
        "sensitivity_subsets": {
            "all_TP_Th_vs_TP": boot_diff(mr_all, reg_all["TabPFN_Plus_ThermoNet_v8"], reg_all["TabPFN_v2_FullBag"]),
            "tensile_only_TP_Th_vs_TP": boot_diff(mr_T, reg_T["TabPFN_Plus_ThermoNet_v8"], reg_T["TabPFN_v2_FullBag"]),
            "exact_grouping_TP_Th_vs_TP": boot_diff(mr_ex, reg_ex["TabPFN_Plus_ThermoNet_v8"], reg_ex["TabPFN_v2_FullBag"]),
            "ProGFM_vs_NoTh": boot_diff(mr_all, reg_all["ProGFM"], reg_all["ProGFM_NoThermo"]),
        },
        "symmetric_two_sided_trimmed_tests": sym_trim,
        "tail_risk_bootstrap_tests": tail_tests,
        "by_metal_class": by_mc,
        "top5_improved_cases": cases[:5],
        "top5_degraded_cases": cases[-5:],
    }


def compute_noise_floor_and_metrics(graphs, splits):
    # Cross-DOI and Within-DOI experimental scatter floor on purified V11 dataset
    p25 = splits["prospective_2025_2026_blind"]
    idx_clean = sorted(set(p25["train_clean_hist_le2024"]) | set(p25["test_prosp_2526_all"]))
    by_cond = defaultdict(list)
    by_doi_cond = defaultdict(list)
    for gi in idx_clean:
        g = graphs[gi]
        if not math.isfinite(g["y_ys"]) or float(g["y_ys"]) <= 0:
            continue
        ckey = tuple(sorted((k, round(float(v), 2)) for k, v in g["comp_at"].items() if float(v) >= 0.005))
        tkey = round(float(g["test_temp_C"]) / 10.0) * 10.0
        doi = (g.get("doi") or "").strip().lower()
        cond = (ckey, tkey, str(g["test_mode"]))
        by_cond[cond].append((doi, float(g["y_ys"])))
        if doi:
            by_doi_cond[(doi, cond)].append(float(g["y_ys"]))

    cross_sds, cross_ranges = [], []
    for cond, items in by_cond.items():
        dois = {d for d, _ in items if d}
        if len(dois) >= 2:
            vals = np.array([v for _, v in items], dtype=float)
            cross_sds.append(float(np.std(vals, ddof=1)))
            cross_ranges.append(float(vals.max() - vals.min()))
    within_sds = [float(np.std(vals, ddof=1)) for vals in by_doi_cond.values() if len(vals) >= 2]

    noise_floor = {
        "n_cross_doi_groups": len(cross_sds),
        "cross_doi_SD_median_MPa": round(float(np.median(cross_sds)), 1) if cross_sds else 0.0,
        "cross_doi_SD_mean_MPa": round(float(np.mean(cross_sds)), 1) if cross_sds else 0.0,
        "cross_doi_SD_RMS_MPa": round(float(np.sqrt(np.mean(np.square(cross_sds)))), 1) if cross_sds else 0.0,
        "cross_doi_range_median_MPa": round(float(np.median(cross_ranges)), 1) if cross_ranges else 0.0,
        "n_within_doi_groups": len(within_sds),
        "within_doi_SD_median_MPa": round(float(np.median(within_sds)), 1) if within_sds else 0.0,
    }

    def calc_metrics(yt, yp):
        m = np.isfinite(yt) & np.isfinite(yp)
        y, p = yt[m], yp[m]
        err = p - y
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        sd = float(np.std(y))
        r2 = float(1.0 - np.sum(err ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-9))
        mape = float(100.0 * np.mean(np.abs(err) / np.maximum(np.abs(y), 10.0)))
        return {"n": int(m.sum()), "sd_MPa": round(sd, 1), "rmse_MPa": round(rmse, 1),
                "mae_MPa": round(mae, 1), "r2": round(r2, 3), "mape_pct": round(mape, 1)}

    s4g = splits["suite_4g_clean_deconfounded"]
    split_specs = [
        ("clean_multimetal", "clean_multimetal", [i for f in splits["clean_multimetal_5fold"] for i in f.get("test", f.get("val", []))]),
        ("strict_doi_comp", "strict_doi_comp", [i for f in splits["strict_doi_comp_5fold"] for i in f.get("test", f.get("val", []))]),
        ("clean_steel", "clean_steel", [i for f in splits["clean_steel_5fold"] for i in f.get("test", f.get("val", []))]),
        ("clean_hea", "clean_hea", [i for f in splits["clean_hea_5fold"] for i in f.get("test", f.get("val", []))]),
        ("prospective_2526/all_2526", "prospective_2526", p25["test_prosp_2526_all"]),
        ("prospective_2526/in_tdb_2526", "prospective_2526", p25["test_prosp_2526_in_tdb"]),
        ("prospective_2526/out_tdb_2526", "prospective_2526", p25["test_prosp_2526_out_tdb"]),
        ("4g_clean_multimetal/strict_doi_comp_ge3", "4g_clean_multimetal", s4g["clean_multimetal"]["test_ge3_steps_strict_doi_comp"]),
        ("4g_elsevier_same_source/strict_doi_comp_ge3", "4g_elsevier_same_source", s4g["elsevier_same_source"]["test_ge3_steps_strict_doi_comp"]),
        ("4g_clean_steel_ex_maraging/strict_doi_comp_ge3", "4g_clean_steel_ex_maraging", s4g["clean_steel_ex_maraging"]["test_ge3_steps_strict_doi_comp"]),
        ("4g_assessed_tdb_domain/strict_doi_comp_ge3", "4g_assessed_tdb_domain", s4g["assessed_tdb_domain"]["test_ge3_steps_strict_doi_comp"]),
    ]

    metrics_by_split = {}
    for label, tag, idxs in split_specs:
        preds = load_aligned_preds(tag, idxs, graphs)
        yt = np.array([graphs[i]["y_ys"] for i in idxs], dtype=float)
        row = {}
        for out_k, pred_k in [("TabPFN", "TabPFN_v2_FullBag"), ("CB_MAE", "CatBoost_MAE_Aligned"),
                              ("ProGFM", "ProGFM"), ("Dual50", "Dual50")]:
            if pred_k in preds:
                row[out_k] = calc_metrics(yt, preds[pred_k]["ys"])
        metrics_by_split[label] = row

    return {"literature_noise_floor": noise_floor, "metrics_by_split": metrics_by_split}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(BASE_DIR / "data/alloyproc"))
    ap.add_argument("--out-dir", default=str(BASE_DIR / "results"))
    ap.add_argument("--ckpt", default=str(BASE_DIR / "checkpoints/thermopro_eq_production.pt"))
    args = ap.parse_args()

    d_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    av8.D_DIR = d_dir
    av8.OUT_DIR = out_dir

    graphs = torch.load(d_dir / "alloyproc_graphs.pt", weights_only=False)
    splits = json.loads((d_dir / "alloyproc_splits.json").read_text(encoding="utf-8"))

    res = {
        "highT_corrected": recompute_true_highT_and_conformal(graphs, splits, out_dir, Path(args.ckpt)),
        "multiroute_tail_risk": analyze_multiroute_tail_risk(graphs, splits),
    }
    p1 = out_dir / "highT_and_tail_risk_results.json"
    p1.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[SAVED] {p1}")

    nf = compute_noise_floor_and_metrics(graphs, splits)
    p2 = out_dir / "absolute_error_and_noise_floor.json"
    p2.write_text(json.dumps(nf, indent=2), encoding="utf-8")
    print(f"[SAVED] {p2}")

    print("\n=== NOISE FLOOR V11 ===")
    print(json.dumps(nf["literature_noise_floor"], indent=2))
    print("\n=== HIGH-T TRUE SPLITS V11 ===")
    for sk, v in res["highT_corrected"]["highT_true_splits"].items():
        m = v["models"]
        print(f"  {sk:25s} ({v['n_YS']:3d}/{v['n_UTS_pure_tensile']:3d}) | CB043={m['CatBoost_RT_FixedTc043']['YS_rmse']}/{m['CatBoost_RT_FixedTc043']['UTS_rmse']} | TP+t(WH)={m['TabPFN_RT_CalphadTc0_JointWH']['YS_rmse']}/{m['TabPFN_RT_CalphadTc0_JointWH']['UTS_rmse']} | ProGFM={m['ProGFM']['YS_rmse']}/{m['ProGFM']['UTS_rmse']} | Dual={m['Dual50_Phys']['YS_rmse']}/{m['Dual50_Phys']['UTS_rmse']}")
    print("\n=== CONFORMAL TABLE 3 V11 ===")
    for sk, v in res["highT_corrected"]["conformal_true_splits"].items():
        p, cb, tp = v["AlloyProGFM"], v["CQR_CatBoost"], v["CQR_TabPFN"]
        print(f"  {sk:45s} n={v['n']:4d} | CB={cb['cov_pct']}%/{cb['winkler_90']:.0f} | TP={tp['cov_pct']}%/{tp['winkler_90']:.0f} | Pro={p['cov_pct']}%/{p['winkler_90']:.0f} (rho={p['spearman_rho']:+.2f}) | p={v['ProGFM_vs_CQR_CB_winkler']['p_doi']:.4f}/{v['ProGFM_vs_CQR_TP_winkler']['p_doi']:.4f}")
    print("\n=== MULTI-ROUTE TAIL RISK V11 ===")
    mr = res["multiroute_tail_risk"]
    print(f"  n_groups={mr['n_groups']} (tensile={mr['n_groups_tensile']}, exact={mr['n_groups_exact']})")
    for mn in ("ProGFM", "ProGFM_NoThermo", "Dual50", "TabPFN_v2_FullBag", "TabPFN_Plus_ThermoNet_v8", "CatBoost_MAE_Aligned"):
        if mn in mr["tail_table"]:
            print(f"  {mn:26s}: {mr['tail_table'][mn]}")
    print("  Sensitivity:", json.dumps(mr["sensitivity_subsets"], indent=2))
    print("  Symmetric Trim:", json.dumps(mr["symmetric_two_sided_trimmed_tests"], indent=2))
    print("  Tail Bootstrap Tests:", json.dumps(mr["tail_risk_bootstrap_tests"], indent=2))


if __name__ == "__main__":
    main()
