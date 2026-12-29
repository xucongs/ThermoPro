#!/usr/bin/env python3
"""Contextual XML verification of extracted multi-step alloy records using a local vLLM server."""

import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import gzip
import json
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

VERIFY_SYSTEM_PROMPT = """You are a strict metallurgical data auditor verifying a single extracted alloy mechanical-property record against excerpts from its source journal article XML.

Return ONLY a single compact JSON object (no markdown fences, no extra prose) with these exact keys:
{
  "is_monolithic_alloy": true or false,
  "ys_semantic_ok": true or false,
  "ys_error_type": "ok" | "applied_or_aging_stress" | "strengthening_increment" | "fatigue_stress" | "uts_or_other_metric" | "composite_or_irradiated" | "wrong_condition_or_ungrounded",
  "uts_semantic_ok": true or false,
  "el_semantic_ok": true or false,
  "verified_test_mode": "T" | "C" | "U",
  "process_major_error": true or false,
  "evidence_quote": "short verbatim quote (<=110 chars) from excerpt supporting your verdict"
}

Strict metallurgical audit rules:
1. is_monolithic_alloy = false if the tested material is a metal-matrix composite reinforced with ceramic/carbon particles/fibers (e.g., graphene, GNP, CNT, SiC, TiC, TiB2, B4C, Al2O3, Y2O3-added MMC >1 wt%, WC-Co cermet), a surface coating/cladding layer only, a dissimilar weld/brazed joint only, or a neutron/ion/proton-irradiated specimen. Pure monolithic alloys, steels, HEAs, Ni superalloys, Al/Ti/Mg/Cu alloys (including AM/LPBF/WAAM/DED bulk alloys) -> true.
2. ys_semantic_ok = true ONLY if the extracted YS_MPa value clearly represents an experimental yield strength (YS, Rp0.2, ReL, sigma_0.2, sigma_y, 0.2% proof stress, compressive yield strength CYS) of this alloy/condition (allowing +-2 MPa rounding).
   Set ys_semantic_ok = false if that number in the excerpt is actually:
   - an applied external stress, creep stress, residual stress, or stress-aging stress ("applied_or_aging_stress")
   - a calculated strengthening contribution or increment Delta_sigma / Δσ_p / Δσ_gb / Δσ_ss ("strengthening_increment")
   - a fatigue stress amplitude / sigma_min / sigma_max / fatigue limit ("fatigue_stress")
   - a UTS / ultimate strength / fracture strength / hardness / temperature / strain ("uts_or_other_metric")
   - not supported by the excerpt or belongs to a clearly different alloy/condition ("wrong_condition_or_ungrounded").
3. uts_semantic_ok: if UTS_MPa is null, set true. Otherwise set true only if UTS_MPa matches measured ultimate tensile (or compressive) strength.
4. el_semantic_ok: if EL_pct is null, set true. Otherwise set true only if EL_pct matches measured elongation / fracture strain (%).
5. verified_test_mode: "C" if compression test / compressive yield strength; "T" if tensile test; "U" if genuinely unclear.
6. process_major_error = true ONLY if the extracted processing sequence clearly contradicts the paper (e.g., water quenching recorded as furnace cooling, or completely fabricated heat treatment). Minor omitted steps or standard abbreviations -> false."""


def classify_metal_class_v11(at_comp: dict):
    """Purely stoichiometric alloy-family classifier (ZERO title/text substring bug!)."""
    if not at_comp:
        return "other_metal", "Other_Alloy"
    top_el, top_f = max(at_comp.items(), key=lambda x: float(x[1]))
    top_f = float(top_f)
    dS = -sum(float(c) * math.log(float(c)) for c in at_comp.values() if float(c) > 1e-6)
    if dS >= 1.05 and top_f <= 0.55:
        ref_f = sum(float(at_comp.get(e, 0.0)) for e in ("Mo", "Nb", "Ta", "V", "W", "Hf", "Zr", "Ti"))
        if ref_f >= 0.55 and float(at_comp.get("Fe", 0.0)) < 0.05:
            return "hea", "Refractory_HEA"
        if float(at_comp.get("Al", 0.0)) >= 0.03:
            return "hea", "3dTM_Al_HEA"
        return "hea", "3dTM_Cantor_HEA"
    if top_el == "Al" and top_f >= 0.65:
        if float(at_comp.get("Zn", 0.0)) >= 0.01:
            return "aluminum", "Al_7xxx_ZnMgCu"
        if float(at_comp.get("Cu", 0.0)) >= 0.008:
            return "aluminum", "Al_2xxx_Cu"
        if float(at_comp.get("Mg", 0.0)) >= 0.015 and float(at_comp.get("Si", 0.0)) < 0.005:
            return "aluminum", "Al_5xxx_Mg"
        if float(at_comp.get("Si", 0.0)) >= 0.003:
            return "aluminum", "Al_6xxx_MgSi"
        return "aluminum", "Al_Other"
    if top_el == "Ti" and top_f >= 0.60:
        if float(at_comp.get("Al", 0.0)) >= 0.04 and float(at_comp.get("V", 0.0)) >= 0.02:
            return "titanium", "Ti_6Al4V_AlphaBeta"
        return "titanium", "Ti_Other"
    if top_el == "Ni" and top_f >= 0.45:
        return "nickel_superalloy", "Ni_Superalloy"
    if top_el == "Fe" and top_f >= 0.50:
        if float(at_comp.get("Cr", 0.0)) >= 0.11:
            return "steel", "stainless_all"
        return "steel", "cryo_structural_steel"
    if top_el == "Mg" and top_f >= 0.65:
        return "other_metal", "Mg_Alloy"
    if top_el == "Zr" and top_f >= 0.65:
        return "other_metal", "Zr_Alloy"
    if top_el == "Cu" and top_f >= 0.65:
        return "other_metal", "Cu_Alloy"
    return "other_metal", "Other_Alloy"


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def parse_xml_for_verification(path_str: str):
    """Extract (doi, title, abstract, plain_text_with_tables) from an Elsevier or JATS .xml.gz."""
    p = Path(path_str)
    try:
        raw = gzip.open(p, "rb").read().decode("utf-8", errors="ignore")
    except Exception:
        return None

    # Fast DOI extraction
    doi = ""
    m_doi = re.search(r"<(?:prism:doi|dc:identifier|ce:doi|article-id[^>]*pub-id-type=[\"']doi[\"'])[^>]*>([^<]+)<", raw, re.I)
    if m_doi:
        doi = re.sub(r"^doi:\s*", "", m_doi.group(1).strip(), flags=re.I).lower()
    if not doi:
        # Fallback from Elsevier filename 10.1016_j.msea...xml.gz
        stem = p.name.replace(".xml.gz", "").replace(".xml", "")
        if stem.startswith("10."):
            doi = stem.replace("_", "/", 1).lower()

    title, abstract = "", ""
    tables_lines = []
    try:
        root = ET.fromstring(raw)
        for el in root.iter():
            tg = _strip_ns(el.tag).lower()
            if not title and tg in ("title", "article-title"):
                t = _clean_text("".join(el.itertext()))
                if len(t) > 12:
                    title = t[:350]
            elif not abstract and tg in ("abstract", "description"):
                a = _clean_text("".join(el.itertext()))
                if len(a) > 40:
                    abstract = a[:900]
            elif tg in ("table", "table-wrap"):
                rows_txt = []
                for row in el.iter():
                    rtg = _strip_ns(row.tag).lower()
                    if rtg in ("row", "tr"):
                        cells = [_clean_text("".join(c.itertext())) for c in row if _strip_ns(c.tag).lower() in ("entry", "td", "th")]
                        if any(cells):
                            rows_txt.append(" | ".join(cells))
                if rows_txt:
                    cap = ""
                    for c in el.iter():
                        if _strip_ns(c.tag).lower() in ("caption", "label"):
                            cap = _clean_text("".join(c.itertext()))[:180]
                            break
                    tables_lines.append((f"[TABLE: {cap}] " if cap else "[TABLE] ") + " ; ".join(rows_txt[:40]))
    except Exception:
        pass

    plain = _clean_text(re.sub(r"<[^>]+>", " ", raw))
    table_blob = "\n".join(tables_lines)
    return (doi, title, abstract, plain, table_blob)


def build_context_excerpt(rec: dict, xml_info: tuple, max_chars: int = 2600) -> str:
    _, title, abstract, plain, table_blob = xml_info
    ys = rec.get("YS_MPa")
    uts = rec.get("UTS_MPa")
    el = rec.get("EL_pct")
    chunks = []
    if title:
        chunks.append(f"TITLE: {title}")
    if abstract:
        chunks.append(f"ABSTRACT: {abstract[:650]}")

    # Search priority 1: table rows mentioning YS or UTS
    targets = []
    if ys is not None:
        iv = int(round(float(ys)))
        targets.extend([f"{float(ys):.1f}".rstrip("0").rstrip("."), str(iv), f"{iv:,}", str(iv - 1), str(iv + 1)])
        if float(ys) >= 500:
            targets.append(f"{float(ys)/1000.0:.2f}")
    if uts is not None:
        iu = int(round(float(uts)))
        targets.extend([str(iu), f"{iu:,}"])

    seen_spans = []
    # Check tables first (structured property tables are highest signal!)
    if table_blob and ys is not None:
        iv = int(round(float(ys)))
        pat = re.compile(rf"(?<!\d)(?:{re.escape(str(iv))}|{re.escape(str(iv-1))}|{re.escape(str(iv+1))}|{re.escape(f'{iv:,}')})(?:\.\d+)?(?!\d)")
        for m in list(pat.finditer(table_blob))[:3]:
            s = max(0, m.start() - 260)
            e = min(len(table_blob), m.end() + 260)
            chunks.append("TABLE_EXCERPT: " + table_blob[s:e])

    # Check body text around YS occurrences
    if plain and ys is not None:
        iv = int(round(float(ys)))
        cands = [str(iv), f"{iv:,}", str(iv - 1), str(iv + 1)]
        if float(ys) >= 500:
            cands.append(f"{float(ys)/1000.0:.2f}")
        pat = re.compile(r"(?<!\d)(?:" + "|".join(re.escape(c) for c in cands) + r")(?:\.\d+)?(?!\d)")
        for m in pat.finditer(plain):
            if any(abs(m.start() - ps) < 300 for ps in seen_spans):
                continue
            seen_spans.append(m.start())
            s = max(0, m.start() - 240)
            e = min(len(plain), m.end() + 240)
            chunks.append("TEXT_EXCERPT: " + plain[s:e])
            if len(seen_spans) >= 4:
                break

    # Also grab one snippet mentioning compression/tensile/heat-treatment if space remains
    if plain and len("\n".join(chunks)) < max_chars - 300:
        m_test = re.search(r"(?:tensile|compressive|compression)\s+(?:test|specimen|properties|yield)", plain, re.I)
        if m_test:
            s = max(0, m_test.start() - 120)
            e = min(len(plain), m_test.end() + 220)
            chunks.append("TEST_MODE_EXCERPT: " + plain[s:e])

    joined = "\n".join(chunks)
    return joined[:max_chars]


def salvage_json(text: str) -> dict:
    s = (text or "").strip()
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    # Regex fallback for partial JSON
    out = {}
    for k in ("is_monolithic_alloy", "ys_semantic_ok", "uts_semantic_ok", "el_semantic_ok", "process_major_error"):
        mb = re.search(rf'"{k}"\s*:\s*(true|false)', s, re.I)
        if mb:
            out[k] = mb.group(1).lower() == "true"
    for k in ("ys_error_type", "verified_test_mode", "evidence_quote"):
        ms = re.search(rf'"{k}"\s*:\s*"([^"]*)"', s)
        if ms:
            out[k] = ms.group(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", required=True)
    ap.add_argument("--xml-dirs", nargs="+", required=True)
    ap.add_argument("--model-dir", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--gpu-util", type=float, default=0.88)
    ap.add_argument("--parse-workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    all_recs = [json.loads(l) for l in open(args.in_jsonl, encoding="utf-8") if l.strip()]
    shard_recs = [(i, r) for i, r in enumerate(all_recs) if (i % args.num_shards) == args.shard_id]
    needed_dois = {(r.get("doi") or "").lower().strip() for _, r in shard_recs if r.get("doi")}
    print(f"[Shard {args.shard_id}/{args.num_shards}] Records={len(shard_recs):,} / {len(all_recs):,} | unique DOIs={len(needed_dois):,}", flush=True)

    # Index XML files (only parse those needed by this shard when filename matches, else parse all)
    xml_paths = []
    for xd in args.xml_dirs:
        p = Path(xd)
        if p.exists():
            xml_paths.extend(sorted(p.glob("*.xml.gz")))
    # Pre-filter Elsevier XMLs by filename DOI to save parse time (keep all JATS PMC*.xml.gz!)
    filtered_paths = []
    for xp in xml_paths:
        nm = xp.name
        if nm.startswith("10."):
            fdoi = nm.replace(".xml.gz", "").replace("_", "/", 1).lower()
            if fdoi in needed_dois:
                filtered_paths.append(str(xp))
        else:
            filtered_paths.append(str(xp))
    print(f"[Shard {args.shard_id}] Parsing {len(filtered_paths):,} XML files with {args.parse_workers} workers...", flush=True)

    doi_to_xml = {}
    with ProcessPoolExecutor(max_workers=args.parse_workers) as ex:
        for res in ex.map(parse_xml_for_verification, filtered_paths, chunksize=32):
            if res is not None and res[0] in needed_dois:
                doi_to_xml[res[0]] = res
    print(f"[Shard {args.shard_id}] Matched {len(doi_to_xml):,}/{len(needed_dois):,} DOIs to raw XML in {time.time()-t0:.1f}s", flush=True)

    # Load vLLM
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    llm = LLM(
        model=args.model_dir,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_util,
        max_model_len=4096,
        trust_remote_code=True,
        enforce_eager=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=220)

    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    prompts_buf = []
    meta_buf = []
    stats = Counter()

    def flush_batch(fw):
        if not prompts_buf:
            return
        outs = llm.generate(prompts_buf, sp, use_tqdm=False)
        for (orig_i, rec, has_xml, excerpt), o in zip(meta_buf, outs):
            raw_reply = o.outputs[0].text.strip()
            ver = salvage_json(raw_reply)
            # Default conservative fallback if JSON malformed
            is_mono = bool(ver.get("is_monolithic_alloy", True))
            ys_ok = bool(ver.get("ys_semantic_ok", False)) if rec.get("YS_MPa") is not None else True
            uts_ok = bool(ver.get("uts_semantic_ok", True))
            el_ok = bool(ver.get("el_semantic_ok", True))
            v_mode = str(ver.get("verified_test_mode", rec.get("test_mode", "U"))).upper()
            if v_mode not in ("T", "C", "U"):
                v_mode = rec.get("test_mode", "U")
            proc_err = bool(ver.get("process_major_error", False))
            ys_err_type = str(ver.get("ys_error_type", "ok" if ys_ok else "wrong_condition_or_ungrounded"))
            quote = str(ver.get("evidence_quote", ""))[:180]

            # Fix metal_class stoichiometrically!
            comp = rec.get("comp_at") or rec.get("composition_at") or {}
            new_mc, new_af = classify_metal_class_v11(comp)
            old_mc = rec.get("metal_class")
            if old_mc != new_mc:
                stats["metal_class_fixed"] += 1

            rec_out = dict(rec)
            rec_out["orig_idx"] = orig_i
            rec_out["metal_class_v10_old"] = old_mc
            rec_out["metal_class"] = new_mc
            rec_out["alloy_family"] = new_af
            rec_out["v11_semantic_audit"] = {
                "has_xml": has_xml,
                "is_monolithic_alloy": is_mono,
                "ys_semantic_ok": ys_ok,
                "ys_error_type": ys_err_type,
                "uts_semantic_ok": uts_ok,
                "el_semantic_ok": el_ok,
                "verified_test_mode": v_mode,
                "process_major_error": proc_err,
                "evidence_quote": quote,
                "xml_excerpt_head": excerpt[:320],
            }
            stats["total"] += 1
            if not is_mono:
                stats["reject_composite_or_irrad"] += 1
            elif not ys_ok:
                stats[f"reject_ys:{ys_err_type}"] += 1
            elif proc_err:
                stats["reject_process_major_error"] += 1
            else:
                stats["keep_passed"] += 1
            fw.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
        fw.flush()
        prompts_buf.clear()
        meta_buf.clear()

    with open(out_p, "w", encoding="utf-8") as fw:
        for idx_in_shard, (orig_i, rec) in enumerate(shard_recs, 1):
            doi = (rec.get("doi") or "").lower().strip()
            xml_info = doi_to_xml.get(doi)
            if xml_info is None:
                # No raw XML matched -> mark has_xml=False, pass through without LLM call
                comp = rec.get("comp_at") or rec.get("composition_at") or {}
                new_mc, new_af = classify_metal_class_v11(comp)
                rec_out = dict(rec)
                rec_out["orig_idx"] = orig_i
                rec_out["metal_class_v10_old"] = rec.get("metal_class")
                rec_out["metal_class"] = new_mc
                rec_out["alloy_family"] = new_af
                rec_out["v11_semantic_audit"] = {
                    "has_xml": False,
                    "is_monolithic_alloy": True,
                    "ys_semantic_ok": True,
                    "ys_error_type": "no_xml_passthrough",
                    "uts_semantic_ok": True,
                    "el_semantic_ok": True,
                    "verified_test_mode": rec.get("test_mode", "U"),
                    "process_major_error": False,
                    "evidence_quote": "",
                }
                stats["no_xml"] += 1
                stats["total"] += 1
                fw.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                continue

            excerpt = build_context_excerpt(rec, xml_info)
            user_msg = (
                f"EXTRACTED RECORD:\n"
                f"  DOI: {rec.get('doi')}\n"
                f"  Alloy: {rec.get('alloy_name')}\n"
                f"  YS_MPa: {rec.get('YS_MPa')}\n"
                f"  UTS_MPa: {rec.get('UTS_MPa')}\n"
                f"  EL_pct: {rec.get('EL_pct')}\n"
                f"  test_temp_C: {rec.get('test_temp_C')}\n"
                f"  test_mode: {rec.get('test_mode')}\n"
                f"  process_sig: {rec.get('process_sig')}\n"
                f"  raw_process_text: {str(rec.get('raw_process_text',''))[:220]}\n\n"
                f"SOURCE ARTICLE EXCERPTS:\n{excerpt}\n\n"
                f"Output ONLY the JSON verification verdict:"
            )
            chat = [
                {"role": "system", "content": VERIFY_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            prompt_str = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            prompts_buf.append(prompt_str)
            meta_buf.append((orig_i, rec, True, excerpt))

            if len(prompts_buf) >= args.batch_size:
                flush_batch(fw)
                print(
                    f"[Shard {args.shard_id} | {idx_in_shard:4d}/{len(shard_recs)} | {time.time()-t0:5.1f}s] "
                    f"keep={stats['keep_passed']} comp_irrad={stats['reject_composite_or_irrad']} "
                    f"mc_fix={stats['metal_class_fixed']}",
                    flush=True,
                )
        flush_batch(fw)

    sum_p = out_p.with_suffix(".stats.json")
    sum_p.write_text(json.dumps(dict(stats), indent=2), encoding="utf-8")
    print(f"[Shard {args.shard_id} DONE in {time.time()-t0:.1f}s] {dict(stats)}", flush=True)


if __name__ == "__main__":
    main()
