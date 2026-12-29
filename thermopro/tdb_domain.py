#!/usr/bin/env python3
"""Pairwise Redlich-Kister excess-parameter parser for CALPHAD domain-of-applicability screening."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
TDB_DIR = BASE_DIR / "data/calphad_tdbs"

TDB_FILES = {
    "mc_fe": "mc_fe_v2062_clean.tdb",
    "mc_ni": "mc_ni_v2036_clean.tdb",
    "mc_al": "mc_al_v2037_clean.tdb",
    "cost507": "COST507-modified.tdb",
}


def parse_tdb_assessed_pairs(tdb_path: Path):
    """
    Parse EVERY genuine CALPHAD binary assessment in a TDB file:
      1. Substitutional mixing: PARAMETER L(PHASE, A,B...;k) with non-zero body
      2. CEF Interstitial/Compound cross-sublattice terms: PARAMETER G(SOLID, A:B...;0) or L(SOLID, A:B,VA;k)
         (e.g. Fe-C, Cr-C, Fe-N in FCC_A1/BCC_A2/CEMENTITE where C/N/B sit on sublattice 2!)
    Note: Still strictly distinguishes LIQUID interaction L(LIQUID, A,B) from solid-phase terms!
    """
    txt = tdb_path.read_text(encoding="latin-1").upper()
    stmts = [s.strip() for s in txt.split("!")]
    pair_phases = defaultdict(set)
    for st in stmts:
        m = re.search(r"PARAMETER\s+([LG])\(\s*([A-Z0-9_]+)\s*,\s*([^;]+);([^!]*)", st)
        if not m:
            continue
        kind, ph, subl, body = m.group(1), m.group(2), m.group(3), m.group(4)
        body_clean = re.sub(r"\s+", "", body)
        if re.match(r"^[0-9.]+;0(?:\.0*)?;[0-9.]+N", body_clean):
            continue
        sub_lists = [[e.strip() for e in sub.split(",") if e.strip() and e.strip() not in ("VA", "/-")] for sub in subl.split(":")]
        if kind == "L":
            # Same-sublattice mixing A,B
            for els in sub_lists:
                if len(els) >= 2:
                    for i in range(len(els)):
                        for j in range(i + 1, len(els)):
                            a, b = sorted((els[i], els[j]))
                            pair_phases[(a, b)].add(ph)
            # Interstitial-on-sub2 mixing (e.g. L(FCC_A1, FE:C,VA;0))
            if ph != "LIQUID" and len(sub_lists) >= 2:
                for e1 in sub_lists[0]:
                    for e2 in sub_lists[1]:
                        if e1 != e2:
                            a, b = sorted((e1, e2))
                            pair_phases[(a, b)].add(ph)
        elif kind == "G" and ph != "LIQUID" and len(sub_lists) >= 2:
            # Cross-sublattice compound/interstitial endmember (e.g. G(CEMENTITE, FE:C), G(FCC_A1, FE:C), G(L12, NI:AL))
            s0 = [e for e in sub_lists[0]]
            s1 = [e for e in sub_lists[1]]
            for e1 in s0:
                for e2 in s1:
                    if e1 != e2:
                        a, b = sorted((e1, e2))
                        pair_phases[(a, b)].add(ph)
    return dict(pair_phases)


def load_all_tdb_assessed_maps(tdb_dir: Path = TDB_DIR):
    maps = {}
    for tk, fn in TDB_FILES.items():
        p = tdb_dir / fn
        if p.exists():
            maps[tk] = parse_tdb_assessed_pairs(p)
    return maps


def check_comp_assessed_in_tdb(comp_at: dict, pair_phases: dict, min_frac: float = 0.02, require_solid: bool = True):
    """
    Returns (is_valid, n_pairs_total, n_pairs_liquid, n_pairs_liq_solid, missing_pairs).
    Checks all binary pairs among major elements (at. frac >= min_frac).
    """
    els = sorted({k.upper() for k, v in comp_at.items() if float(v) >= min_frac})
    if len(els) <= 1:
        return True, 0, 0, 0, []
    n_tot, n_liq, n_ls = 0, 0, 0
    missing = []
    for i in range(len(els)):
        for j in range(i + 1, len(els)):
            pair = (els[i], els[j])
            n_tot += 1
            phs = pair_phases.get(pair, set())
            has_l = "LIQUID" in phs
            has_s = bool(phs - {"LIQUID"})
            if has_l:
                n_liq += 1
            if has_l and has_s:
                n_ls += 1
            if not (has_l and (has_s if require_solid else True)):
                missing.append(f"{pair[0]}-{pair[1]}")
    ok = (n_ls == n_tot) if require_solid else (n_liq == n_tot)
    return ok, n_tot, n_liq, n_ls, missing


def select_best_assessed_tdb(comp_at: dict, metal_class: str, tdb_maps: dict, min_frac: float = 0.02):
    """Return the preferred TDB key if 100% of major pairs are assessed (LIQUID+SOLID) AND >=95% atoms supported."""
    order = {
        "steel": ["mc_fe", "mc_ni"],
        "nickel_superalloy": ["mc_ni", "mc_fe"],
        "hea": ["mc_ni", "mc_fe"],
        "aluminum": ["mc_al", "cost507"],
        "titanium": ["cost507"],
        "other_metal": ["cost507", "mc_al", "mc_fe", "mc_ni"],
    }.get(metal_class, ["mc_fe", "mc_ni", "mc_al", "cost507"])

    # Also build element set per TDB (elements appearing in at least 1 LIQUID+SOLID assessed pair)
    for tk in order:
        pp = tdb_maps.get(tk, {})
        valid_els = {e for (a, b), phs in pp.items() if "LIQUID" in phs and bool(phs - {"LIQUID"}) for e in (a, b)}
        cov = sum(float(v) for k, v in comp_at.items() if k.upper() in valid_els)
        tot = sum(float(v) for v in comp_at.values())
        if tot <= 0 or (cov / tot) < 0.95:
            continue
        ok, _, _, _, _ = check_comp_assessed_in_tdb(comp_at, pp, min_frac=min_frac, require_solid=True)
        if ok:
            return tk
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6-bank-dir", default=str(BASE_DIR / "data/calphad_pretrain"))
    ap.add_argument("--out-dir", default=str(BASE_DIR / "data/calphad_pretrain"))
    args = ap.parse_args()

    v6_dir = Path(args.v6_bank_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tdb_maps = load_all_tdb_assessed_maps(TDB_DIR)
    fn_to_tk = {v: k for k, v in TDB_FILES.items()}
    for tk in TDB_FILES:
        fn_to_tk[tk] = tk

    tdb_summary = {}
    for tk, fn in TDB_FILES.items():
        pp = tdb_maps[tk]
        liq_p = sorted(f"{a}-{b}" for (a, b), phs in pp.items() if "LIQUID" in phs)
        ls_p = sorted(f"{a}-{b}" for (a, b), phs in pp.items() if "LIQUID" in phs and bool(phs - {"LIQUID"}))
        tdb_summary[tk] = {
            "tdb_file": fn,
            "n_pairs_any_L": len(pp),
            "n_pairs_liquid_L": len(liq_p),
            "n_pairs_liquid_and_solid_L": len(ls_p),
            "liquid_and_solid_pairs_sample": ls_p[:30],
        }
        print(f"[TDB {tk:8s} | {fn:25s}] any_L={len(pp):3d} | liq_L={len(liq_p):3d} | liq+solid_L={len(ls_p):3d}", flush=True)

    # Filter v6 PyCalphad bank strictly to 100%-assessed LIQUID+SOLID trajectories
    import torch
    meta_p = v6_dir / "calphad_pretrain_meta.jsonl"
    npz_p = v6_dir / "calphad_pretrain_arrays.npz"
    bank_p = v6_dir / "calphad_pretrain_bank.pt"
    z6 = np.load(npz_p)
    b6 = torch.load(bank_p, weights_only=False)

    keep_rows = []
    keep_meta = []
    tot_by_tdb, keep_by_tdb = Counter(), Counter()
    tot_by_mc, keep_by_mc = Counter(), Counter()
    drop_reasons = Counter()
    subsys_cnt = Counter()

    with open(meta_p, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            r = json.loads(line)
            raw_tdb = r.get("tdb_file") or r.get("tdb") or ""
            tk = fn_to_tk.get(raw_tdb, "")
            mc = r.get("metal_class", "unknown")
            tot_by_tdb[tk] += 1
            tot_by_mc[mc] += 1
            pp = tdb_maps.get(tk, {})
            comp = r.get("comp_at") or {}
            ok, n_tot, n_l, n_ls, missing = check_comp_assessed_in_tdb(comp, pp, min_frac=0.02, require_solid=True)
            if ok:
                keep_rows.append(idx)
                r["tdb_key"] = tk
                r["assessed_100pct_liq_solid"] = True
                keep_meta.append(r)
                keep_by_tdb[tk] += 1
                keep_by_mc[mc] += 1
                maj = sorted(k.upper() for k, v in comp.items() if float(v) >= 0.02)
                subsys_cnt[f"{mc}::{'-'.join(maj[:4])}"] += 1
            else:
                for mp in missing[:2]:
                    drop_reasons[f"{tk}::{mp}"] += 1

    keep_idx = np.array(keep_rows, dtype=np.int64)
    keep_t = torch.from_numpy(keep_idx)
    out_npz = {k: z6[k][keep_idx] for k in z6.files}
    np.savez_compressed(out_dir / "calphad_pretrain_assessed_arrays.npz", **out_npz)
    out_bank = {}
    for k, v in b6.items():
        if torch.is_tensor(v):
            out_bank[k] = v[keep_t].clone()
        elif isinstance(v, list):
            out_bank[k] = [v[i] for i in keep_rows]
        else:
            out_bank[k] = v
    torch.save(out_bank, out_dir / "calphad_pretrain_assessed_bank.pt")
    with open(out_dir / "calphad_pretrain_assessed_meta.jsonl", "w", encoding="utf-8") as fw:
        for r in keep_meta:
            fw.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit = {
        "tdb_binary_interaction_audit": tdb_summary,
        "v6_bank_total": int(sum(tot_by_tdb.values())),
        "v7_assessed_100pct_liq_solid_total": int(len(keep_idx)),
        "v7_assessed_state_points": int(len(keep_idx) * 15),
        "v7_retention_pct": round(100.0 * len(keep_idx) / max(sum(tot_by_tdb.values()), 1), 2),
        "by_tdb": {tk: {"kept": keep_by_tdb[tk], "total_v6": tot_by_tdb[tk], "retention_pct": round(100.0 * keep_by_tdb[tk] / max(tot_by_tdb[tk], 1), 1)} for tk in sorted(tot_by_tdb)},
        "by_metal_class": {mc: {"kept": keep_by_mc[mc], "total_v6": tot_by_mc[mc]} for mc in sorted(tot_by_mc)},
        "n_unique_assessed_subsystems": len(subsys_cnt),
        "top_dropped_unassessed_pairs": drop_reasons.most_common(25),
    }
    (out_dir / "tdb_pairwise_domain_coverage.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "tdb_binary_interaction_audit"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
