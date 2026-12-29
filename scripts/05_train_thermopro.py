#!/usr/bin/env python3
"""Train Stage-2 ThermoPro ensembles across validation, strict double-holdout, and shift regimes."""

import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / ".pydeps"))
sys.path.insert(0, str(BASE_DIR / ".pydeps_v4"))
sys.path.insert(0, str(BASE_DIR / "src"))

import train_utils_v6 as tu6
from thermopro.metrics import evaluate_predictions, regression_metrics
from run_v61_scaling_ablations_5seed import compute_far_ood_indices


def _patch_csv(csv_path: Path):
    orig_fn = tu6.load_raw_phys_rt_matrix
    def _loader(meta, csv_path_arg=None):
        return orig_fn(meta, csv_path=csv_path if csv_path_arg is None else csv_path_arg)
    tu6.load_raw_phys_rt_matrix = _loader


def eval_with_cov(graphs, idx_list, pred):
    ev = evaluate_predictions(graphs, idx_list, pred)
    if "ys_pi90_lo" in pred and "ys_pi90_hi" in pred:
        yt = np.array([graphs[i]["y_ys"] for i in idx_list], dtype=float)
        m = np.isfinite(yt) & np.isfinite(pred["ys_pi90_lo"]) & np.isfinite(pred["ys_pi90_hi"])
        if m.any():
            l, h, yp = pred["ys_pi90_lo"][m], pred["ys_pi90_hi"][m], pred["ys"][m]
            ev["ys_pi90_cov_pct"] = round(float(100.0 * np.mean((yt[m] >= l) & (yt[m] <= h))), 2)
            ev["ys_pi90_mean_width_MPa"] = round(float(np.mean(h - l)), 1)
            ev["ys_winkler_90"] = round(float(np.mean((h - l) + 20.0 * np.maximum(l - yt[m], 0.0) + 20.0 * np.maximum(yt[m] - h, 0.0))), 1)
            if "ys_std" in pred:
                rho, _ = stats.spearmanr(pred["ys_std"][m], np.abs(yt[m] - yp))
                ev["ys_spearman_std_abserr"] = round(float(rho), 4) if np.isfinite(rho) else 0.0
    return ev


def run_cv_v8(name, folds, graphs, meta, thermo_ckpt, device, out_dir, seeds=(42, 43, 44), epochs=90):
    print(f"\n================ ALLOY-PROGFM v8 (CV): {name} ================", flush=True)
    all_te = [i for f in folds for i in f["test"]]
    i2p = {g: p for p, g in enumerate(all_te)}
    N = len(all_te)
    keys = ["ys", "uts", "el", "hv", "hp", "k_hp", "c_hp", "ys_std", "ys_pi90_lo", "ys_pi90_hi"]
    oof = {k: np.full(N, np.nan) for k in keys}
    t0 = time.time()
    for fi, f in enumerate(folds):
        tr, te = f["train"], f["test"]
        pos = [i2p[i] for i in te]
        p = tu6.train_predict_ensemble_v6(
            graphs, tr, te, meta, thermo_ckpt=thermo_ckpt,
            seeds=tuple(s + 10 * fi for s in seeds), epochs=epochs, device=device,
        )
        for k in keys:
            oof[k][pos] = p[k]
        ys_t = np.array([graphs[i]["y_ys"] for i in te], dtype=float)
        m = np.isfinite(ys_t)
        print(f"  [{name} fold {fi+1}/{len(folds)} | n={len(te)} | {time.time()-t0:5.1f}s] YS={np.sqrt(np.mean((p['ys'][m]-ys_t[m])**2)):.1f}", flush=True)
    ev = eval_with_cov(graphs, all_te, oof)
    print(f"  [SUM v8 {name}] YS={ev['YS']['rmse']:5.1f} UTS={ev['UTS']['rmse']:5.1f} EL={ev['EL']['rmse']:4.2f} Viol={ev['physics_UTS_ge_YS']['violation_pct']:.2f}% PI90={ev.get('ys_pi90_cov_pct',0):.1f}% Wink={ev.get('ys_winkler_90',0):.0f}", flush=True)
    np.savez_compressed(out_dir / f"oof_v8_{name}.npz", all_test_idx=np.array(all_te), **{k: oof[k] for k in keys})
    (out_dir / f"v8_{name}.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")


def run_split_v8(name, tr, te_dict, graphs, meta, thermo_ckpt, device, out_dir, seeds=(42, 43, 44), epochs=90, model_kwargs=None, shuffle_step_thermo=False):
    print(f"\n================ ALLOY-PROGFM v8 (SPLIT): {name} (tr={len(tr)}, shuffle_step={shuffle_step_thermo}) ================", flush=True)
    all_te = sorted({i for lst in te_dict.values() for i in lst})
    i2p = {g: p for p, g in enumerate(all_te)}
    t0 = time.time()

    if shuffle_step_thermo:
        # R1-M3 ablation: preserve 53-d `th_summary` untouched, but permute per-step `th_step_phys` across valid steps!
        orig_get_bank = tu6.get_thermo_augmented_bank
        def _shuffled_bank(gs, m_meta, t_ck, device="cuda:0", use_thermo=True):
            bk = orig_get_bank(gs, m_meta, t_ck, device=device, use_thermo=use_thermo)
            if use_thermo and "th_step_phys" in bk:
                bk = dict(bk)
                sp = bk["th_step_phys"].clone()
                plen = bk["proc_len"].cpu().numpy()
                rng = np.random.RandomState(2028)
                for bi in range(sp.shape[0]):
                    L_i = int(plen[bi])
                    if L_i >= 2:
                        perm = rng.permutation(L_i)
                        if np.all(perm == np.arange(L_i)):
                            perm = np.roll(perm, 1)
                        sp[bi, :L_i] = sp[bi, perm]
                bk["th_step_phys"] = sp
            return bk
        tu6.get_thermo_augmented_bank = _shuffled_bank
        try:
            p = tu6.train_predict_ensemble_v6(
                graphs, tr, all_te, meta, thermo_ckpt=thermo_ckpt, seeds=seeds, epochs=epochs, device=device, model_kwargs=model_kwargs
            )
        finally:
            tu6.get_thermo_augmented_bank = orig_get_bank
    else:
        p = tu6.train_predict_ensemble_v6(
            graphs, tr, all_te, meta, thermo_ckpt=thermo_ckpt, seeds=seeds, epochs=epochs, device=device, model_kwargs=model_kwargs
        )

    res = {}
    for sk, slist in te_dict.items():
        if not slist:
            continue
        pos = [i2p[i] for i in slist]
        sub_p = {k: p[k][pos] for k in p if isinstance(p[k], np.ndarray) and p[k].shape[0] == len(all_te)}
        ev = eval_with_cov(graphs, slist, sub_p)
        res[sk] = ev
        print(f"  [SUM v8 {name}/{sk} | {time.time()-t0:5.1f}s] n={len(slist)} YS={ev['YS']['rmse']:5.1f} UTS={ev['UTS']['rmse']:5.1f} EL={ev['EL']['rmse']:4.2f} Viol={ev['physics_UTS_ge_YS']['violation_pct']:.2f}% PI90={ev.get('ys_pi90_cov_pct',0):.1f}% Wink={ev.get('ys_winkler_90',0):.0f}", flush=True)
    npz_d = {"all_test_idx": np.array(all_te)}
    for k, v in p.items():
        if isinstance(v, np.ndarray):
            npz_d[k] = v
    np.savez_compressed(out_dir / f"oof_v8_{name}.npz", **npz_d)
    (out_dir / f"v8_{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


def run_lofo_shard_v8(graphs, meta, splits, thermo_ckpt, device, out_dir, shard, n_shards, merge, epochs=90):
    fams = list(splits["clean_lofo_multimetal"].items())
    if merge:
        all_idx, parts = [], []
        keys = ["ys", "uts", "el", "hv", "hp", "k_hp", "c_hp", "ys_std", "ys_pi90_lo", "ys_pi90_hi"]
        for sh in range(n_shards):
            z = np.load(out_dir / f"_v8_lofo_sh{sh}.npz")
            all_idx.append(z["all_test_idx"])
            parts.append({k: z[k] for k in keys})
        idx_all = np.concatenate(all_idx)
        oof = {k: np.concatenate([p[k] for p in parts]) for k in keys}
        ev = eval_with_cov(graphs, idx_all.tolist(), oof)
        np.savez_compressed(out_dir / "oof_v8_clean_lofo.npz", all_test_idx=idx_all, **oof)
        (out_dir / "v8_clean_lofo.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
        print(f"[MERGED v8 clean_lofo] n={len(idx_all)} YS={ev['YS']['rmse']:.1f} UTS={ev['UTS']['rmse']:.1f} EL={ev['EL']['rmse']:.2f}", flush=True)
        return

    my_fams = [(i, k, v) for i, (k, v) in enumerate(fams) if i % n_shards == shard]
    keys = ["ys", "uts", "el", "hv", "hp", "k_hp", "c_hp", "ys_std", "ys_pi90_lo", "ys_pi90_hi"]
    all_idx, buf = [], {k: [] for k in keys}
    t0 = time.time()
    for fi, fam, fv in my_fams:
        p = tu6.train_predict_ensemble_v6(
            graphs, fv["train"], fv["test"], meta, thermo_ckpt=thermo_ckpt,
            seeds=(42 + 10 * fi, 43 + 10 * fi), epochs=epochs, device=device,
        )
        all_idx.extend(fv["test"])
        for k in keys:
            buf[k].append(p[k])
        yt = np.array([graphs[i]["y_ys"] for i in fv["test"]], dtype=float)
        m = np.isfinite(yt)
        print(f"  [v8 LOFO sh={shard} | {fi+1:2d}/{len(fams)} ({fam:22s}) n={len(fv['test']):4d} | {time.time()-t0:5.1f}s] YS={np.sqrt(np.mean((p['ys'][m]-yt[m])**2)):.1f}", flush=True)
    np.savez_compressed(out_dir / f"_v8_lofo_sh{shard}.npz", all_test_idx=np.array(all_idx), **{k: np.concatenate(buf[k]) for k in keys})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--thermo-ckpt", default=str(BASE_DIR / "checkpoints/thermonet_v7_production.pt"))
    ap.add_argument("--data-dir", default=str(BASE_DIR / "data/alloyproc"))
    ap.add_argument("--out-dir", default=str(BASE_DIR / "results"))
    ap.add_argument("--tag", default="v8")
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=3)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    d_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag
    _patch_csv(d_dir / f"tabular_features_{tag}.csv")
    tu6._ensure_cudnn_ok(args.device)

    graphs = torch.load(d_dir / f"dataset_graphs_{tag}.pt", weights_only=False)
    meta = json.loads((d_dir / f"feature_metadata_{tag}.json").read_text(encoding="utf-8"))
    splits = json.loads((d_dir / f"splits_{tag}.json").read_text(encoding="utf-8"))
    ck = args.thermo_ckpt if Path(args.thermo_ckpt).exists() else None

    for s in args.suite.split(","):
        s = s.strip()
        if s == "clean_multimetal":
            run_cv_v8("clean_multimetal", splits["clean_multimetal_5fold"], graphs, meta, ck, args.device, out_dir, epochs=args.epochs)
        elif s == "strict_doi_comp":
            run_cv_v8("strict_doi_comp", splits["strict_doi_comp_5fold"], graphs, meta, ck, args.device, out_dir, epochs=args.epochs)
        elif s == "clean_steel":
            run_cv_v8("clean_steel", splits["clean_steel_5fold"], graphs, meta, ck, args.device, out_dir, epochs=args.epochs)
        elif s == "clean_hea":
            run_cv_v8("clean_hea", splits["clean_hea_5fold"], graphs, meta, ck, args.device, out_dir, epochs=args.epochs)
        elif s == "clean_lofo":
            run_lofo_shard_v8(graphs, meta, splits, ck, args.device, out_dir, args.shard, args.n_shards, args.merge, epochs=args.epochs)
        elif s == "suite_4g":
            for sub_k, sub_v in splits["suite_4g_clean_deconfounded"].items():
                run_split_v8(
                    f"4g_{sub_k}", sub_v["train_le2_steps"],
                    {
                        "all_ge3": sub_v["test_ge3_steps_all"],
                        "unseen_ge3": sub_v["test_ge3_steps_unseen_groups"],
                        "strict_doi_comp_ge3": sub_v["test_ge3_steps_strict_doi_comp"],
                    },
                    graphs, meta, ck, args.device, out_dir, epochs=args.epochs,
                )
            # R1-M3 causal attribution ablations on assessed_tdb_domain (NoThermo + StepShuffle!)
            sub_v = splits["suite_4g_clean_deconfounded"]["assessed_tdb_domain"]
            te_doa = {
                "all_ge3": sub_v["test_ge3_steps_all"],
                "unseen_ge3": sub_v["test_ge3_steps_unseen_groups"],
                "strict_doi_comp_ge3": sub_v["test_ge3_steps_strict_doi_comp"],
            }
            run_split_v8("4g_assessed_tdb_domain_nothermo", sub_v["train_le2_steps"], te_doa, graphs, meta, None, args.device, out_dir, seeds=(42, 43, 44, 45, 46), epochs=args.epochs, model_kwargs={"use_thermo_pretrain": False})
            run_split_v8("4g_assessed_tdb_domain_step_shuffle", sub_v["train_le2_steps"], te_doa, graphs, meta, ck, args.device, out_dir, seeds=(42, 43, 44, 45, 46), epochs=args.epochs, shuffle_step_thermo=True)
            run_split_v8("4g_assessed_tdb_domain_5seed", sub_v["train_le2_steps"], te_doa, graphs, meta, ck, args.device, out_dir, seeds=(42, 43, 44, 45, 46), epochs=args.epochs)
        elif s == "r1_m3_only":
            sub_v = splits["suite_4g_clean_deconfounded"]["assessed_tdb_domain"]
            te_doa = {
                "all_ge3": sub_v["test_ge3_steps_all"],
                "unseen_ge3": sub_v["test_ge3_steps_unseen_groups"],
                "strict_doi_comp_ge3": sub_v["test_ge3_steps_strict_doi_comp"],
            }
            run_split_v8("4g_assessed_tdb_domain_step_shuffle", sub_v["train_le2_steps"], te_doa, graphs, meta, ck, args.device, out_dir, seeds=(42, 43, 44, 45, 46), epochs=args.epochs, shuffle_step_thermo=True)
            run_split_v8("4g_assessed_tdb_domain_5seed", sub_v["train_le2_steps"], te_doa, graphs, meta, ck, args.device, out_dir, seeds=(42, 43, 44, 45, 46), epochs=args.epochs)
        elif s == "suite_4d":
            s4d = splits["suite_4d_unseen_highT"]
            te_d = {
                "unseen_ge450C": s4d["test_unseen_comp_ge450C"], "unseen_ge600C": s4d["test_unseen_comp_ge600C"],
                "seen_ge450C": s4d["test_seen_comp_ge450C"], "seen_ge600C": s4d["test_seen_comp_ge600C"],
                "unseen_in_tdb_ge450C": s4d["test_unseen_in_tdb_ge450C"], "seen_in_tdb_ge450C": s4d["test_seen_in_tdb_ge450C"],
            }
            run_split_v8("4d_unseen_highT", s4d["train_le350C_no_unseen_gks"], te_d, graphs, meta, ck, args.device, out_dir, epochs=args.epochs)
            run_split_v8("4d_unseen_highT_nogate_abl", s4d["train_le350C_no_unseen_gks"], te_d, graphs, meta, ck, args.device, out_dir, epochs=args.epochs, model_kwargs={"t_tr_hi": 2000.0})
        elif s == "prospective_2526":
            sp = splits["prospective_2025_2026_blind"]
            te_p = {
                "all_2526": sp["test_prosp_2526_all"], "unseen_2526": sp["test_prosp_2526_unseen"],
                "in_tdb_2526": sp["test_prosp_2526_in_tdb"], "out_tdb_2526": sp["test_prosp_2526_out_tdb"],
            }
            run_split_v8("prospective_2526", sp["train_clean_hist_le2024"], te_p, graphs, meta, ck, args.device, out_dir, epochs=args.epochs)
            run_split_v8("prospective_2526_nothermo", sp["train_clean_hist_le2024"], te_p, graphs, meta, None, args.device, out_dir, epochs=args.epochs, model_kwargs={"use_thermo_pretrain": False})


if __name__ == "__main__":
    main()
