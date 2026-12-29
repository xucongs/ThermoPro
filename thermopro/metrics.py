#!/usr/bin/env python3
"""Multi-target regression, physical consistency, pairwise route regret, and bootstrap metrics."""


from collections import defaultdict
import math
import numpy as np
from scipy import stats


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    n = int(mask.sum())
    if n < 2:
        return {"n": n, "rmse": np.nan, "mae": np.nan, "r2": np.nan, "spearman": np.nan}
    yt, yp = y_true[mask], y_pred[mask]
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan
    if np.std(yp) < 1e-12 or np.std(yt) < 1e-12:
        rho = 0.0
    else:
        rho = float(stats.spearmanr(yt, yp).statistic)
    return {"n": n, "rmse": rmse, "mae": mae, "r2": r2, "spearman": rho}


def physical_violation_rate(ys_pred, uts_pred, tol=1e-3):
    ys_p = np.asarray(ys_pred, dtype=np.float64)
    uts_p = np.asarray(uts_pred, dtype=np.float64)
    mask = np.isfinite(ys_p) & np.isfinite(uts_p)
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "n_violations": 0, "violation_pct": 0.0, "max_inversion_MPa": 0.0}
    diff = ys_p[mask] - uts_p[mask]  # >0 is unphysical (YS > UTS)
    viol = diff > tol
    return {
        "n": n,
        "n_violations": int(viol.sum()),
        "violation_pct": float(100.0 * np.mean(viol)),
        "max_inversion_MPa": float(np.max(np.maximum(diff, 0.0))),
    }


def same_alloy_pairwise_metrics(graphs, indices, y_true, y_pred, min_delta=0.0):
    """
    Evaluate true processing sensitivity on pairs (i, j) sharing the EXACT same
    canonical_formula, test_temp_C, and test_mode, but having DIFFERENT thermomechanical trajectories.
    Pure composition-only models achieve exactly 50.0% accuracy (ties scored 0.5).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    by_alloy = defaultdict(list)
    for pos, g_idx in enumerate(indices):
        if not (np.isfinite(y_true[pos]) and np.isfinite(y_pred[pos])):
            continue
        g = graphs[g_idx]
        key = (g["canonical_formula"], round(float(g["test_temp_C"]), 1), g["test_mode"])
        by_alloy[key].append((g["process_sig"], float(y_true[pos]), float(y_pred[pos])))

    correct = 0.0
    total_pairs = 0
    delta_abs_errs = []
    alloy_rhos = []
    n_multi_alloys = 0

    for key, items in by_alloy.items():
        # Group by distinct process_sig just in case
        by_proc = defaultdict(list)
        for psig, yt, yp in items:
            by_proc[psig].append((yt, yp))
        if len(by_proc) < 2:
            continue
        proc_vals = [(float(np.mean([v[0] for v in vs])), float(np.mean([v[1] for v in vs]))) for vs in by_proc.values()]
        n_multi_alloys += 1

        if len(proc_vals) >= 3:
            yts = np.array([v[0] for v in proc_vals])
            yps = np.array([v[1] for v in proc_vals])
            if np.std(yts) > 1e-9:
                if np.std(yps) < 1e-12:
                    alloy_rhos.append(0.0)
                else:
                    r = stats.spearmanr(yts, yps).statistic
                    if np.isfinite(r):
                        alloy_rhos.append(float(r))

        m = len(proc_vals)
        for a in range(m):
            for b in range(a + 1, m):
                dt = proc_vals[a][0] - proc_vals[b][0]
                if abs(dt) <= max(min_delta, 1e-6):
                    continue
                dp = proc_vals[a][1] - proc_vals[b][1]
                total_pairs += 1
                delta_abs_errs.append(abs(dp - dt))
                if abs(dp) < 1e-9:
                    correct += 0.5  # tie -> coin flip
                elif (dp > 0 and dt > 0) or (dp < 0 and dt < 0):
                    correct += 1.0

    return {
        "n_alloys": n_multi_alloys,
        "n_pairs": total_pairs,
        "pair_acc_pct": float(100.0 * correct / total_pairs) if total_pairs > 0 else np.nan,
        "delta_mae": float(np.mean(delta_abs_errs)) if delta_abs_errs else np.nan,
        "within_alloy_spearman": float(np.mean(alloy_rhos)) if alloy_rhos else np.nan,
    }


def evaluate_predictions(graphs, indices, pred_dict):
    """
    Full multi-target + physical consistency + same-alloy pairwise evaluation.
    pred_dict has keys 'ys', 'uts', 'el' (arrays aligned with `indices`).
    """
    y_ys = np.array([graphs[i]["y_ys"] for i in indices], dtype=np.float64)
    y_uts = np.array([graphs[i]["y_uts"] for i in indices], dtype=np.float64)
    y_el = np.array([graphs[i]["y_el"] for i in indices], dtype=np.float64)

    res = {
        "YS": regression_metrics(y_ys, pred_dict["ys"]),
        "UTS": regression_metrics(y_uts, pred_dict["uts"]),
        "EL": regression_metrics(y_el, pred_dict["el"]),
        "physics_UTS_ge_YS": physical_violation_rate(pred_dict["ys"], pred_dict["uts"]),
        "pairwise_YS_all": same_alloy_pairwise_metrics(graphs, indices, y_ys, pred_dict["ys"], min_delta=0.0),
        "pairwise_YS_sig50": same_alloy_pairwise_metrics(graphs, indices, y_ys, pred_dict["ys"], min_delta=50.0),
        "pairwise_UTS_all": same_alloy_pairwise_metrics(graphs, indices, y_uts, pred_dict["uts"], min_delta=0.0),
        "pairwise_EL_all": same_alloy_pairwise_metrics(graphs, indices, y_el, pred_dict["el"], min_delta=0.0),
        "pairwise_EL_sig2": same_alloy_pairwise_metrics(graphs, indices, y_el, pred_dict["el"], min_delta=2.0),
    }
    return res


def paired_significance_test(y_true, pred_ours, pred_base, n_boot=2000, seed=42):
    """Paired bootstrap 95% CI on RMSE difference (ours - base; negative = ours better) + Wilcoxon p-value on abs errors."""
    yt = np.asarray(y_true, dtype=np.float64)
    po = np.asarray(pred_ours, dtype=np.float64)
    pb = np.asarray(pred_base, dtype=np.float64)
    m = np.isfinite(yt) & np.isfinite(po) & np.isfinite(pb)
    if m.sum() < 5:
        return {"delta_rmse": np.nan, "ci_low": np.nan, "ci_high": np.nan, "wilcoxon_p": np.nan}
    ae_o = np.abs(po[m] - yt[m])
    ae_b = np.abs(pb[m] - yt[m])
    se_o = (po[m] - yt[m]) ** 2
    se_b = (pb[m] - yt[m]) ** 2

    delta = float(np.sqrt(np.mean(se_o)) - np.sqrt(np.mean(se_b)))
    rng = np.random.RandomState(seed)
    n = len(se_o)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        diffs[b] = math.sqrt(float(np.mean(se_o[idx]))) - math.sqrt(float(np.mean(se_b[idx])))
    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    try:
        w_p = float(stats.wilcoxon(ae_o, ae_b).pvalue)
    except Exception:
        w_p = 1.0
    return {"delta_rmse": delta, "ci_low": ci_lo, "ci_high": ci_hi, "wilcoxon_p": w_p}


def calibration_metrics(y_true, y_mean, y_std, z_alpha=1.64485):
    """Evaluate 90% Prediction Interval empirical coverage, sharpness (mean width), and Gaussian NLL."""
    yt = np.asarray(y_true, dtype=np.float64)
    ym = np.asarray(y_mean, dtype=np.float64)
    ys = np.maximum(np.asarray(y_std, dtype=np.float64), 1e-3)
    m = np.isfinite(yt) & np.isfinite(ym) & np.isfinite(ys)
    if m.sum() < 5:
        return {"coverage_90": np.nan, "mean_width_90": np.nan, "nll": np.nan}
    yt, ym, ys = yt[m], ym[m], ys[m]
    inside = np.abs(yt - ym) <= z_alpha * ys
    nll = float(np.mean(0.5 * np.log(2.0 * np.pi * (ys ** 2)) + 0.5 * ((yt - ym) / ys) ** 2))
    return {
        "coverage_90": float(100.0 * np.mean(inside)),
        "mean_width_90": float(np.mean(2.0 * z_alpha * ys)),
        "nll": nll,
    }
