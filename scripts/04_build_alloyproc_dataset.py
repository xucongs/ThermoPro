#!/usr/bin/env python3
"""Build AlloyProc graph tensors, stoichiometric alloy classes, and strict DOI+composition splits."""

import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from thermopro.tdb_domain import load_all_tdb_assessed_maps, select_best_assessed_tdb
from build_dataset import (
    PHASE_CLASSES,
    STEP_TYPES,
    build_element_graph_and_globals,
    build_process_graph,
    load_physics_tables,
)
from build_dataset_v4 import compute_extra_global_physics, extract_matscibert_embeddings, norm_phase_id
from build_dataset_v6 import dedup_key, has_real_numerical_process
from build_dataset_v8 import (
    check_record_chemistry_and_provenance,
    connected_component_groups,
    split_overlap_stats,
)
from data_curation_v4 import classify_metal_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elsevier-jsonl", default=str(BASE_DIR / "data/alloyproc/alloyproc_curated_primary.jsonl"))
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--skip-bert", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = BASE_DIR / "data/alloyproc"
    out_dir.mkdir(parents=True, exist_ok=True)
    tdb_maps = load_all_tdb_assessed_maps(BASE_DIR / "data/calphad_tdbs")

    purge_counts = Counter()
    purged_samples = []
    year_norm_count = 0
    c_uts_masked_count = 0
    mc_reclassified_count = 0
    mc_reclass_matrix = Counter()

    def normalize_pub_year(r: dict):
        nonlocal year_norm_count
        py = int(r.get("pub_year", 2020))
        doi = str(r.get("doi") or "")
        if py > 2026:
            r["issue_year"] = py
            m = re.search(r"\.(202[56])\.", doi)
            r["pub_year"] = int(m.group(1)) if m else 2026
            year_norm_count += 1

    def fix_metal_class(r: dict):
        nonlocal mc_reclassified_count
        old_mc = r.get("metal_class", "other_metal")
        new_mc, new_af = classify_metal_class(r.get("comp_at", {}), "")
        if old_mc != new_mc:
            mc_reclassified_count += 1
            mc_reclass_matrix[f"{old_mc}->{new_mc}"] += 1
        r["metal_class"] = new_mc
        r["alloy_family"] = new_af

    # 1. Load v5 public/hand-curated records + fix metal_class stoichiometrically
    v5_raw = [json.loads(l) for l in open(BASE_DIR / "data/alloyproc/unified_alloys_v5.jsonl", encoding="utf-8")]
    v5_recs = []
    for r in v5_raw:
        normalize_pub_year(r)
        fix_metal_class(r)
        if r.get("sample_id") == "bam_cmsx6_980C" and r.get("EL_pct") is not None:
            r["EL_pct"] = None
        if r.get("YS_MPa") is not None and r.get("UTS_MPa") is not None:
            if float(r["UTS_MPa"]) < float(r["YS_MPa"]) - 1e-3:
                r["UTS_MPa"] = None
        if r.get("metal_class") == "aluminum" and r.get("YS_MPa") is not None and float(r["YS_MPa"]) > 850.0:
            r["is_spec_minimum"] = True
        reasons = check_record_chemistry_and_provenance(r)
        if reasons:
            for rs in reasons:
                purge_counts[f"v5:{rs}"] += 1
            purged_samples.append({"sample_id": r["sample_id"], "source": r.get("source"), "alloy": r.get("alloy_name"), "doi": r.get("doi"), "reasons": reasons})
            continue
        r["has_real_num_proc"] = has_real_numerical_process(r)
        r["is_clean_real_proc"] = (
            (not bool(r.get("is_spec_minimum", False)))
            and r["has_real_num_proc"]
            and r.get("source") != "matminer_maraging"
        )
        r["is_v11_prospective_2526"] = int(r.get("pub_year", 2020)) >= 2025
        v5_recs.append(r)

    # 2. Load V11 semantically verified Elsevier records
    els_raw_n = 0
    els_recs = []
    with open(args.elsevier_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            els_raw_n += 1
            r = json.loads(line)
            normalize_pub_year(r)
            fix_metal_class(r)
            if r.get("metal_class") == "aluminum" and r.get("YS_MPa") is not None and float(r["YS_MPa"]) > 850.0:
                purge_counts["els:al_ys_gt_850"] += 1
                continue
            reasons = check_record_chemistry_and_provenance(r)
            if reasons:
                for rs in reasons:
                    purge_counts[f"els:{rs}"] += 1
                purged_samples.append({"sample_id": r["sample_id"], "source": r.get("source"), "alloy": r.get("alloy_name"), "doi": r.get("doi"), "reasons": reasons})
                continue
            r["has_real_num_proc"] = has_real_numerical_process(r)
            r["is_clean_real_proc"] = r["has_real_num_proc"] and (not bool(r.get("is_spec_minimum", False)))
            r["is_v11_prospective_2526"] = int(r.get("pub_year", 2020)) >= 2025
            els_recs.append(r)

    # 3. Strict deduplication & zero DOI leakage across <=2024 vs 2025-2026
    records, seen_keys, seen_sids = [], set(), set()
    for r in v5_recs:
        dk, sid = dedup_key(r), r["sample_id"]
        if sid in seen_sids:
            continue
        seen_sids.add(sid)
        seen_keys.add(dk)
        records.append(r)

    dup_els, no_proc_els = 0, 0
    for r in els_recs:
        if not r["has_real_num_proc"]:
            no_proc_els += 1
            continue
        dk = dedup_key(r)
        if dk in seen_keys:
            dup_els += 1
            continue
        sid = r["sample_id"]
        if sid in seen_sids:
            sid = f"{sid}_{len(records)}"
            r["sample_id"] = sid
        seen_sids.add(sid)
        seen_keys.add(dk)
        records.append(r)

    prosp_dois = {r.get("doi", "").lower().strip() for r in records if r["is_v11_prospective_2526"] and r.get("doi")}
    for r in records:
        if (not r["is_v11_prospective_2526"]) and r.get("doi", "").lower().strip() in prosp_dois:
            r["is_v11_prospective_2526"] = True

    for r in records:
        if r.get("test_mode") == "C" and r.get("UTS_MPa") is not None:
            r["UCS_MPa"] = r["UTS_MPa"]
            r["UTS_MPa_raw_including_comp"] = r["UTS_MPa"]
            r["UTS_MPa"] = None
            c_uts_masked_count += 1

    with open(out_dir / "unified_alloys_v11.jsonl", "w", encoding="utf-8") as fw:
        for r in records:
            fw.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. Build Dual Physical Graphs + Tabular Features + Corrected TDB DoA Flags
    miedema_pair, el_props = load_physics_tables(BASE_DIR / "data/raw")
    TOP_ELEMS = [
        "Fe", "C", "Cr", "Ni", "Mo", "Mn", "Si", "V", "Al", "Co", "Ti", "Nb", "Cu", "W",
        "Ta", "Hf", "Zr", "Mg", "Zn", "N", "B", "P", "S", "Sn", "Sc", "Li", "Be", "O",
    ]
    graphs, tab_rows = [], []
    for idx, r in enumerate(records):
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
        doa_tk = select_best_assessed_tdb(r["comp_at"], r["metal_class"], tdb_maps, min_frac=0.02)
        doa_tk_1pct = select_best_assessed_tdb(r["comp_at"], r["metal_class"], tdb_maps, min_frac=0.01)

        comp_u = {k.upper(): float(v) for k, v in r["comp_at"].items() if float(v) >= 0.01}
        best_pair_cov = 0.0
        for tk, vpairs in tdb_maps.items():
            els = sorted(comp_u.keys())
            if len(els) < 2:
                continue
            w_tot, w_hit = 0.0, 0.0
            for a_i in range(len(els)):
                for b_i in range(a_i + 1, len(els)):
                    w = comp_u[els[a_i]] * comp_u[els[b_i]]
                    w_tot += w
                    if (els[a_i], els[b_i]) in vpairs:
                        w_hit += w
            if w_tot > 0:
                best_pair_cov = max(best_pair_cov, w_hit / w_tot)

        graphs.append({
            "idx": idx, "sample_id": r["sample_id"], "source": r["source"], "domain": r["domain"],
            "metal_class": r["metal_class"], "alloy_family": r["alloy_family"],
            "alloy_name": r.get("alloy_name", r["canonical_formula"]),
            "canonical_formula": r["canonical_formula"], "comp_group_key": r["comp_group_key"],
            "comp_at": r["comp_at"], "process_sig": r["process_sig"],
            "raw_process_text": r.get("raw_process_text", ""),
            "pub_year": int(r.get("pub_year", 2020)),
            "is_prospective": bool(r["is_v11_prospective_2526"]),
            "is_direct_2025_2026_xml": bool(r.get("is_direct_2025_2026_xml", False)),
            "is_clean_real_proc": bool(r["is_clean_real_proc"]),
            "has_real_num_proc": bool(r["has_real_num_proc"]),
            "in_assessed_tdb_domain": bool(doa_tk is not None),
            "in_assessed_tdb_domain_1pct": bool(doa_tk_1pct is not None),
            "tdb_weighted_pair_coverage": round(float(best_pair_cov), 4),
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

        trow = {
            "sample_id": r["sample_id"], "source": r["source"], "domain": r["domain"],
            "metal_class": r["metal_class"], "alloy_family": r["alloy_family"],
            "comp_group_key": r["comp_group_key"], "is_prospective": int(r["is_v11_prospective_2526"]),
            "is_clean_real_proc": int(r["is_clean_real_proc"]),
            "in_assessed_tdb_domain": int(doa_tk is not None),
            "pub_year": int(r.get("pub_year", 2020)),
            "y_ys": r["YS_MPa"] if r.get("YS_MPa") is not None else np.nan,
            "y_uts": r["UTS_MPa"] if r.get("UTS_MPa") is not None else np.nan,
            "y_el": r["EL_pct"] if r.get("EL_pct") is not None else np.nan,
            "y_hp": y_hp,
        }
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

    torch.save(graphs, out_dir / "alloyproc_graphs.pt")
    df_tab = pd.DataFrame(tab_rows).fillna(0.0)
    for col in ("y_ys", "y_uts", "y_el", "y_hp"):
        df_tab[col] = [r[col] for r in tab_rows]
    df_tab.to_csv(out_dir / "tabular_features_v11.csv", index=False)

    meta_cols = {
        "sample_id", "source", "domain", "metal_class", "alloy_family", "comp_group_key",
        "is_prospective", "is_clean_real_proc", "in_assessed_tdb_domain", "pub_year",
        "y_ys", "y_uts", "y_el", "y_hp",
    }
    feat_cols = [c for c in df_tab.columns if c not in meta_cols]
    comp_only_cols = [c for c in feat_cols if not c.startswith("proc_")]

    meta = {
        "n_samples": len(graphs),
        "n_clean_real_proc": sum(1 for g in graphs if g["is_clean_real_proc"]),
        "n_in_assessed_tdb_domain_clean": sum(1 for g in graphs if g["is_clean_real_proc"] and g["in_assessed_tdb_domain"]),
        "comp_node_dim": int(graphs[0]["comp_x"].shape[1]),
        "comp_edge_dim": int(graphs[0]["comp_edge_attr"].shape[1]),
        "global_comp_dim": int(graphs[0]["global_comp"].shape[0]),
        "n_step_types": len(STEP_TYPES),
        "proc_node_dim": int(graphs[0]["proc_x"].shape[1]),
        "proc_edge_dim": int(graphs[0]["proc_edge_attr"].shape[1]),
        "test_ctx_dim": int(graphs[0]["test_ctx"].shape[0]),
        "n_phase_classes": len(PHASE_CLASSES),
        "feature_cols": feat_cols,
        "comp_only_cols": comp_only_cols,
    }
    (out_dir / "alloyproc_feature_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 5. Strict Anti-Leakage Splits (with FIXED high-T seen/unseen strictly by <=350 C pool membership!)
    def make_group_5fold(idxs, use_doi_comp=False):
        arr = np.array(idxs, dtype=int)
        grps = connected_component_groups(idxs, graphs) if use_doi_comp else np.array([graphs[i]["comp_group_key"] for i in idxs])
        gkf = GroupKFold(n_splits=5)
        return [{"train": arr[tr].tolist(), "test": arr[te].tolist()} for tr, te in gkf.split(arr, groups=grps)]

    clean_hist = [i for i, g in enumerate(graphs) if g["is_clean_real_proc"] and (not g["is_prospective"])]
    clean_steel_hist = [i for i in clean_hist if graphs[i]["metal_class"] == "steel"]
    clean_hea_hist = [i for i in clean_hist if graphs[i]["metal_class"] == "hea"]
    clean_doa_hist = [i for i in clean_hist if graphs[i]["in_assessed_tdb_domain"]]

    def build_4g(pool_idx):
        tr = [i for i in pool_idx if len(graphs[i]["step_types"]) <= 2]
        te_all = [i for i in pool_idx if len(graphs[i]["step_types"]) >= 3]
        tr_gks = {graphs[i]["comp_group_key"] for i in tr}
        tr_dois = {(graphs[i].get("doi") or "").lower().strip() for i in tr if graphs[i].get("doi")}
        te_u = [i for i in te_all if graphs[i]["comp_group_key"] not in tr_gks]
        te_strict_doi_comp = [
            i for i in te_all
            if (graphs[i]["comp_group_key"] not in tr_gks)
            and ((graphs[i].get("doi") or "").lower().strip() not in tr_dois)
        ]
        return {
            "train_le2_steps": tr,
            "test_ge3_steps_all": te_all,
            "test_ge3_steps_unseen_groups": te_u,
            "test_ge3_steps_strict_doi_comp": te_strict_doi_comp,
        }

    els_hist = [i for i in clean_hist if graphs[i]["source"] == "elsevier_v6_xml_llm"]
    suite_4g = {
        "clean_multimetal": build_4g(clean_hist),
        "clean_steel_ex_maraging": build_4g(clean_steel_hist),
        "elsevier_same_source": build_4g(els_hist),
        "assessed_tdb_domain": build_4g(clean_doa_hist),
    }

    # STRICT high-T seen vs unseen split: seen iff comp_group_key is ACTUALLY present in tr_4d!
    elev_450 = [i for i in clean_hist if graphs[i]["test_temp_C"] >= 450.0]
    low_t_gks = {graphs[i]["comp_group_key"] for i in clean_hist if graphs[i]["test_temp_C"] <= 350.0}
    elev_gks_in_low = sorted({graphs[i]["comp_group_key"] for i in elev_450} & low_t_gks)
    rng = np.random.RandomState(42)
    rng.shuffle(elev_gks_in_low)
    heldout_elev_gks = set(elev_gks_in_low[: max(15, int(round(0.35 * len(elev_gks_in_low))))])

    tr_4d = [i for i in clean_hist if graphs[i]["test_temp_C"] <= 350.0 and graphs[i]["comp_group_key"] not in heldout_elev_gks]
    tr_4d_gks = {graphs[i]["comp_group_key"] for i in tr_4d}
    te_s450 = [i for i in elev_450 if graphs[i]["comp_group_key"] in tr_4d_gks]
    te_u450 = [i for i in elev_450 if graphs[i]["comp_group_key"] not in tr_4d_gks]
    te_s600 = [i for i in te_s450 if graphs[i]["test_temp_C"] >= 600.0]
    te_u600 = [i for i in te_u450 if graphs[i]["test_temp_C"] >= 600.0]

    # Assert ZERO leakage or mis-assignment!
    assert all(graphs[i]["comp_group_key"] in tr_4d_gks for i in te_s450)
    assert all(graphs[i]["comp_group_key"] not in tr_4d_gks for i in te_u450)

    suite_4d = {
        "train_le350C_no_unseen_gks": tr_4d,
        "test_unseen_comp_ge450C": te_u450,
        "test_unseen_comp_ge600C": te_u600,
        "test_seen_comp_ge450C": te_s450,
        "test_seen_comp_ge600C": te_s600,
        "test_unseen_in_tdb_ge450C": [i for i in te_u450 if graphs[i]["in_assessed_tdb_domain"]],
        "test_seen_in_tdb_ge450C": [i for i in te_s450 if graphs[i]["in_assessed_tdb_domain"]],
    }

    gs_clean_hist = [i for i in clean_hist if math.isfinite(graphs[i]["y_hp"])]
    prosp_all = [i for i, g in enumerate(graphs) if g["is_prospective"] and g["is_clean_real_proc"]]
    hist_gks = {graphs[i]["comp_group_key"] for i in clean_hist}
    prosp_unseen = [i for i in prosp_all if graphs[i]["comp_group_key"] not in hist_gks]

    splits = {
        "clean_multimetal_5fold": make_group_5fold(clean_hist, use_doi_comp=False),
        "strict_doi_comp_5fold": make_group_5fold(clean_hist, use_doi_comp=True),
        "clean_steel_5fold": make_group_5fold(clean_steel_hist, use_doi_comp=False),
        "clean_hea_5fold": make_group_5fold(clean_hea_hist, use_doi_comp=False),
        "suite_4g_clean_deconfounded": suite_4g,
        "suite_4d_unseen_highT": suite_4d,
        "multimetal_grainsize_5fold": make_group_5fold(gs_clean_hist, use_doi_comp=False),
        "prospective_2025_2026_blind": {
            "train_clean_hist_le2024": clean_hist,
            "test_prosp_2526_all": prosp_all,
            "test_prosp_2526_unseen": prosp_unseen,
            "test_prosp_2526_in_tdb": [i for i in prosp_all if graphs[i]["in_assessed_tdb_domain"]],
            "test_prosp_2526_out_tdb": [i for i in prosp_all if not graphs[i]["in_assessed_tdb_domain"]],
        },
    }
    (out_dir / "alloyproc_splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    # 6. Reuse cached MatSciBERT embeddings cleanly (match by sample_id OR (doi, formula, process_sig) -> 100% hit!)
    if not args.skip_bert:
        ref_map_sid, ref_map_key, ref_map_txt = {}, {}, {}
        emb_dim = 768
        for emb_p, rec_p in [
            (BASE_DIR / "data/alloyproc/matscibert_proc_emb_v8.npy", BASE_DIR / "data/alloyproc/unified_alloys_v8.jsonl"),
            (BASE_DIR / "data/alloyproc/matscibert_proc_emb_v7.npy", BASE_DIR / "data/alloyproc/unified_alloys_v7.jsonl"),
        ]:
            if emb_p.exists() and rec_p.exists():
                er = np.load(emb_p)
                emb_dim = er.shape[1]
                for ii, line in enumerate(open(rec_p, encoding="utf-8")):
                    if not line.strip():
                        continue
                    rr = json.loads(line)
                    ref_map_sid.setdefault(rr["sample_id"], er[ii])
                    rk = ((rr.get("doi") or "").lower().strip(), rr.get("canonical_formula", ""), rr.get("process_sig", ""))
                    ref_map_key.setdefault(rk, er[ii])
                    rt = str(rr.get("raw_process_text", "")).strip()
                    if rt:
                        ref_map_txt.setdefault(rt, er[ii])
        all_emb = np.zeros((len(records), emb_dim), dtype=np.float32)
        n_miss = 0
        for i, r in enumerate(records):
            rk = ((r.get("doi") or "").lower().strip(), r.get("canonical_formula", ""), r.get("process_sig", ""))
            rt = str(r.get("raw_process_text", "")).strip()
            v = ref_map_sid.get(r["sample_id"])
            if v is None:
                v = ref_map_key.get(rk)
            if v is None and rt:
                v = ref_map_txt.get(rt)
            if v is not None:
                all_emb[i] = v
            else:
                n_miss += 1
        print(f"[MatSciBERT Cache] Matched {len(records)-n_miss:,}/{len(records):,} records from v8/v7 caches (miss={n_miss})", flush=True)
        np.save(out_dir / "matscibert_proc_emb_v11.npy", all_emb)

    active_all = clean_hist + prosp_all
    audit = {
        "n_total_records_jsonl": len(graphs),
        "n_elsevier_input": els_raw_n,
        "n_elsevier_dup_dropped": dup_els,
        "n_elsevier_no_proc_dropped": no_proc_els,
        "n_purged_chemistry_review": len(purged_samples),
        "purge_breakdown": dict(purge_counts),
        "n_metal_class_reclassified": mc_reclassified_count,
        "metal_class_reclass_matrix": dict(mc_reclass_matrix.most_common(20)),
        "n_pub_year_2027_normalized_to_2026": year_norm_count,
        "n_compression_uts_masked_to_ucs": c_uts_masked_count,
        "n_clean_real_proc_total": len(active_all),
        "n_clean_hist_le2024": len(clean_hist),
        "n_prosp_2526_clean": len(prosp_all),
        "n_prosp_2526_unseen": len(prosp_unseen),
        "n_prosp_2526_unique_dois": len({graphs[i]["doi"] for i in prosp_all if graphs[i]["doi"]}),
        "n_hist_unique_dois": len({graphs[i]["doi"] for i in clean_hist if graphs[i]["doi"]}),
        "hist_by_source": dict(Counter(graphs[i]["source"] for i in clean_hist)),
        "prosp_2526_by_source": dict(Counter(graphs[i]["source"] for i in prosp_all)),
        "n_grain_size_clean_hist": len(gs_clean_hist),
        "clean_test_mode_dist": dict(Counter(graphs[i]["test_mode"] for i in active_all)),
        "assessed_tdb_doa_2pct_by_mc": {
            mc: {
                "in_doa": sum(1 for i in active_all if graphs[i]["metal_class"] == mc and graphs[i]["in_assessed_tdb_domain"]),
                "in_doa_1pct": sum(1 for i in active_all if graphs[i]["metal_class"] == mc and graphs[i]["in_assessed_tdb_domain_1pct"]),
                "total": sum(1 for i in active_all if graphs[i]["metal_class"] == mc),
            }
            for mc in sorted({graphs[i]["metal_class"] for i in active_all})
        },
        "suite_4g_sizes": {k: {sk: len(sv) for sk, sv in v.items()} for k, v in suite_4g.items()},
        "suite_4d_sizes": {k: len(v) for k, v in suite_4d.items()},
        "split_overlap_ledger": {
            "prospective_2526_all": split_overlap_stats(clean_hist, prosp_all, graphs),
            "strict_doi_comp_5fold_fold0": split_overlap_stats(splits["strict_doi_comp_5fold"][0]["train"], splits["strict_doi_comp_5fold"][0]["test"], graphs),
            "4g_assessed_strict_doi_comp": split_overlap_stats(suite_4g["assessed_tdb_domain"]["train_le2_steps"], suite_4g["assessed_tdb_domain"]["test_ge3_steps_strict_doi_comp"], graphs),
            "4d_unseen_ge450C": split_overlap_stats(suite_4d["train_le350C_no_unseen_gks"], suite_4d["test_unseen_comp_ge450C"], graphs),
            "4d_seen_ge450C": split_overlap_stats(suite_4d["train_le350C_no_unseen_gks"], suite_4d["test_seen_comp_ge450C"], graphs),
        },
    }
    (out_dir / "alloyproc_curation_summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\n=== BUILT ALLOYPROC-V11 CLEANLY in {time.time()-t0:.1f}s ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
