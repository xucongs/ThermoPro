#!/usr/bin/env python3
"""Generate the Fig. 1 workflow and unified ThermoPro architecture overview."""

import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_FIG = BASE_DIR / "results" / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

# Harmonized muted mineral publication palette
BL_BG, BL_ST, BL_TX = "#DCEAF7", "#1D5FA7", "#143D6B"
TR_BG, TR_ST, TR_TX = "#F9E6DC", "#B85D32", "#7A391A"
SG_BG, SG_ST, SG_TX = "#DCF0E8", "#1B8A6B", "#105A45"
VL_BG, VL_ST, VL_TX = "#ECE7F4", "#6A4C93", "#432D62"
GR_BG, GR_ST, GR_TX = "#EEF1F5", "#6E7681", "#222222"
RD_ST = "#C62828"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def sub(s: str, sz: float = 0.72) -> str:
    return f'<tspan dy="4.0" font-size="{sz:.2f}em">{esc(s)}</tspan><tspan dy="-4.0" font-size="1em">&#8203;</tspan>'


def sup(s: str, sz: float = 0.72) -> str:
    return f'<tspan dy="-5.5" font-size="{sz:.2f}em">{esc(s)}</tspan><tspan dy="5.5" font-size="1em">&#8203;</tspan>'


def txt(x, y, s, size=20, weight="normal", fill="#141414", anchor="middle", style="normal", raw=False):
    c = s if raw else esc(s)
    return f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" font-size="{size}" font-weight="{weight}" font-style="{style}" fill="{fill}" text-anchor="{anchor}">{c}</text>'


def box(x, y, w, h, fill, stroke, rx=9, sw=1.8):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def arrow(x1, y1, x2, y2, color="#222222", sw=2.6, head="arr"):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" marker-end="url(#{head})"/>'


def curved_arrow(d_path, color="#222222", sw=2.4, head="arr"):
    return f'<path d="{d_path}" fill="none" stroke="{color}" stroke-width="{sw}" marker-end="url(#{head})"/>'


def mini_tdb_audit_svg(x, y, w, h):
    """Pairwise CEF binary coverage bars across the 4 open CALPHAD databases (large readable labels)."""
    els = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#FFFFFF" stroke="#222222" stroke-width="1.6"/>']
    rows = [
        ("Fe", 24.4, 7.6, BL_ST),
        ("Ni", 10.7, 2.0, VL_ST),
        ("Al", 5.8,  2.1, SG_ST),
        ("C507", 1.7, 7.4, TR_ST),
    ]
    max_tot = 34.0
    bx0 = x + 66
    bw_max = w - 80
    for idx, (lbl, kept, purged, col) in enumerate(rows):
        yy = y + 16 + idx * 35
        wk = kept / max_tot * bw_max
        wp = purged / max_tot * bw_max
        els.append(txt(x + 58, yy + 17, lbl, size=17.0, weight="bold", fill="#141414", anchor="end"))
        els.append(f'<rect x="{bx0}" y="{yy}" width="{wk:.1f}" height="21" rx="2.5" fill="{col}" stroke="#141414" stroke-width="0.9"/>')
        els.append(f'<rect x="{bx0+wk:.1f}" y="{yy}" width="{wp:.1f}" height="21" rx="2.5" fill="#F4D7D4" stroke="{RD_ST}" stroke-width="0.9" stroke-dasharray="3,2"/>')
    # Clean lower-right legend
    els.append(f'<rect x="{x+w-116}" y="{y+h-50}" width="13" height="13" fill="{BL_ST}" stroke="#141414" stroke-width="0.8"/>')
    els.append(txt(x + w - 98, y + h - 38, "Assessed", size=15.5, weight="bold", fill="#141414", anchor="start"))
    els.append(f'<rect x="{x+w-116}" y="{y+h-28}" width="13" height="13" fill="#F4D7D4" stroke="{RD_ST}" stroke-width="0.8"/>')
    els.append(txt(x + w - 98, y + h - 16, "Unassessed", size=15.0, weight="bold", fill=RD_ST, anchor="start"))
    return "\n".join(els)


def mini_phase_svg(x, y, w, h, rec):
    """Real XH55 multi-phase curve (ThermoNet smooth lines + PyCalphad open circles)."""
    els = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#FFFFFF" stroke="#222222" stroke-width="1.6"/>']
    T_p = np.array(rec["T_pred_K"], dtype=float)
    pf_p = np.array(rec["pf_pred"], dtype=float)
    T_c = np.array(rec["T_cal_K"], dtype=float)
    pf_c = np.array(rec["pf_cal"], dtype=float)
    conv = np.array(rec["conv"], dtype=bool)
    tmin, tmax = float(T_p.min()), float(T_p.max())
    def sx(t): return x + 5 + (t - tmin) / max(tmax - tmin, 1.0) * (w - 10)
    def sy(f): return y + h - 5 - np.clip(f, 0.0, 1.0) * (h - 10)

    specs = [(0, RD_ST, "Liq"), (1, BL_ST, "γ"), (4, SG_ST, "γ'")]
    for ch_idx, col, _ in specs:
        yp = pf_p[:, ch_idx]; yc = pf_c[:, ch_idx]
        pts = " ".join(f"{sx(t):.1f},{sy(f):.1f}" for t, f in zip(T_p, yp))
        els.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.6"/>')
        for t, f, ok in zip(T_c[::2], yc[::2], conv[::2]):
            if ok:
                els.append(f'<circle cx="{sx(t):.1f}" cy="{sy(f):.1f}" r="3.6" fill="#FFFFFF" stroke="{col}" stroke-width="1.7"/>')

    lx, ly = x + w - 68, y + 40
    els.append(f'<rect x="{lx-6}" y="{ly-18}" width="64" height="68" rx="4" fill="#FFFFFF" fill-opacity="0.93" stroke="#CBD5E1" stroke-width="1.0"/>')
    for i, (_, col, lbl) in enumerate(specs):
        yy = ly + i * 21
        els.append(f'<line x1="{lx}" y1="{yy-5}" x2="{lx+15}" y2="{yy-5}" stroke="{col}" stroke-width="2.5"/>')
        els.append(txt(lx + 21, yy, lbl, size=16.5, weight="bold", fill="#141414", anchor="start"))
    return "\n".join(els)


def mini_thermal_route_svg(x, y, w, h):
    """Crisp visual T(t) multi-step heat-treatment curve."""
    els = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#FFFFFF" stroke="#222222" stroke-width="1.6"/>',
        f'<line x1="{x+3}" y1="{y+26}" x2="{x+w-3}" y2="{y+26}" stroke="{RD_ST}" stroke-width="1.5" stroke-dasharray="5,3"/>',
        f'<line x1="{x+3}" y1="{y+74}" x2="{x+w-3}" y2="{y+74}" stroke="{BL_ST}" stroke-width="1.4" stroke-dasharray="5,3"/>',
        txt(x + w - 8, y + 20, f'T{sub("sol")}', size=16.5, weight="bold", fill=RD_ST, anchor="end", raw=True),
        txt(x + w - 8, y + 68, f'T{sub("sv")}', size=16.5, weight="bold", fill=BL_ST, anchor="end", raw=True),
    ]
    pts = [
        (x + 8, y + h - 10),
        (x + 24, y + 42), (x + 62, y + 42),
        (x + 70, y + 56), (x + 112, y + 56),
        (x + 122, y + h - 12), (x + 142, y + h - 12),
        (x + 152, y + 92), (x + 190, y + 92),
        (x + 198, y + 112), (x + 236, y + 112),
        (x + 250, y + h - 12),
    ]
    pstr = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
    els.append(f'<polyline points="{pstr}" fill="none" stroke="{SG_ST}" stroke-width="3.0" stroke-linejoin="round"/>')
    for px, py in [(43, 42), (91, 56), (132, h - 12), (171, 92)]:
        els.append(f'<circle cx="{x+px}" cy="{y+py}" r="4.2" fill="{SG_ST}" stroke="#FFFFFF" stroke-width="1.2"/>')
    els.append(txt(x + 43, y + 64, "Hom", size=15.5, weight="bold", fill=SG_TX))
    els.append(txt(x + 91, y + 48, "Sol", size=15.5, weight="bold", fill=SG_TX))
    els.append(txt(x + 132, y + h - 26, "Q", size=16.0, weight="bold", fill=BL_TX))
    els.append(txt(x + 190, y + 138, "Age", size=15.5, weight="bold", fill=TR_TX))
    return "\n".join(els)


def build_svg():
    extras = json.loads((BASE_DIR / "results/pub_plot_extras.json").read_text(encoding="utf-8"))
    cache11 = json.loads((BASE_DIR / "results/figure_plot_cache.json").read_text(encoding="utf-8"))
    xh55 = cache11["curves4_v11"]["nickel_superalloy"]

    els_mat = ["Ni", "Cr", "Fe", "Mo", "Al"]
    e0 = np.array(extras["xh55_edges"])[:, :, 0] * 50.0
    xh_all = extras["xh55_els"]
    kidx = [xh_all.index(e) for e in els_mat]
    dh_mat = e0[np.ix_(kidx, kidx)].round(0).astype(int)

    W, H = 1480, 1120
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '<marker id="arr" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.2 L 8.8 5 L 0 8.8 z" fill="#222222"/></marker>',
        '<marker id="arr_bl" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.2 L 8.8 5 L 0 8.8 z" fill="#1D5FA7"/></marker>',
        '<marker id="arr_sg" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.2 L 8.8 5 L 0 8.8 z" fill="#1B8A6B"/></marker>',
        '<marker id="arr_tr" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.2 L 8.8 5 L 0 8.8 z" fill="#B85D32"/></marker>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    # ---
    # ROW 1 (a): 4-Stage Physical-Metallurgy Workflow (LARGE READABLE FONTS!)
    # ---
    parts.append(txt(20, 48, "a", size=46, weight="bold", fill="#000000", anchor="start"))

    # Stage 1: CALPHAD TDB Domain Filter
    parts.append(txt(202, 54, "CALPHAD TDB Domain", size=22.0, weight="bold", fill=BL_TX))
    parts.append(mini_tdb_audit_svg(66, 70, 272, 160))
    parts.append(txt(202, 266, "42,653 Phase Curves", size=21.0, weight="bold", fill="#141414"))
    parts.append(txt(202, 296, "4 TDBs · 249 subsystems", size=18.5, fill=BL_TX, weight="bold"))

    parts.append(arrow(350, 150, 396, 150, sw=2.8))

    # Stage 2: ThermoPro-Eq Encoder
    parts.append(txt(540, 54, "ThermoPro-Eq Encoder", size=22.0, weight="bold", fill=BL_TX))
    parts.append(mini_phase_svg(408, 70, 264, 160, xh55))
    parts.append(txt(540, 266, f'&gt;3.5×10{sup("5")}× vs. 16-core CPU', size=18.5, weight="bold", fill="#141414", raw=True))
    parts.append(txt(540, 296, "Zero-shot &amp; thermal refs", size=18.5, fill=SG_TX, weight="bold", raw=True))

    parts.append(arrow(684, 150, 730, 150, sw=2.8))

    # Stage 3: Multi-Step Processing T(t)
    parts.append(txt(874, 54, "Multi-Step Processing", size=22.0, weight="bold", fill=SG_TX))
    parts.append(mini_thermal_route_svg(742, 70, 264, 160))
    parts.append(txt(874, 266, "AlloyProc (8,973)", size=21.0, weight="bold", fill="#141414"))
    parts.append(txt(874, 296, "1,635 + 667 prospective", size=18.5, fill=TR_TX, weight="bold"))

    parts.append(arrow(1018, 150, 1064, 150, sw=2.8))

    # Stage 4: 4 Compact Quantitative Output Pillars
    pillars = [
        (BL_ST, f'Phase & G{sub("m")}(c, T)', "60 unseen + 18 thermal refs", True),
        (SG_ST, "Transfer & Tail Risk", "291 + 83 route groups", False),
        (TR_ST, "High-T & Conformal", "UTS ≥ YS · 90% PI", False),
        (VL_ST, "Alloy & Route Design", "92.1% pass (N = 179)", False),
    ]
    px0, py0 = 1080, 44
    for i, (col, hd, sb, is_raw) in enumerate(pillars):
        yy = py0 + i * 70
        parts.append(f'<rect x="{px0}" y="{yy}" width="7.5" height="52" rx="3.5" fill="{col}"/>')
        parts.append(txt(px0 + 20, yy + 22, hd, size=21.5, weight="bold", fill="#141414", anchor="start", raw=is_raw))
        parts.append(txt(px0 + 20, yy + 48, sb, size=18.0, fill="#444444", anchor="start"))

    parts.append('<line x1="28" y1="336" x2="1452" y2="336" stroke="#CBD5E1" stroke-width="1.6"/>')

    # ---
    # ROW 2 LEFT (b): Alloy-Process Graph & Real 5x5 Miedema Matrix
    # ---
    parts.append(txt(20, 392, "b", size=46, weight="bold", fill="#000000", anchor="start"))
    parts.append(txt(376, 392, "Alloy–process graph & Miedema bias", size=26.5, weight="bold", fill="#141414"))

    def bracket(x1, x2, y_top, col, lbl):
        return (
            f'<path d="M {x1} {y_top+10} L {x1} {y_top} L {x2} {y_top} L {x2} {y_top+10}" fill="none" stroke="{col}" stroke-width="1.8"/>'
            + txt((x1 + x2) / 2, y_top - 9, lbl, size=19.5, weight="bold", fill=col)
        )

    parts.append(bracket(40, 294, 456, BL_ST, "Elements"))
    parts.append(bracket(310, 514, 456, SG_ST, "Process"))
    parts.append(bracket(530, 712, 456, GR_ST, "T queries"))

    for i, (el, bg, st) in enumerate([("Ni", BL_BG, BL_ST), ("Cr", BL_BG, BL_ST), ("Fe", BL_BG, BL_ST), ("Mo", BL_BG, BL_ST), ("Al", TR_BG, TR_ST)]):
        tx = 40 + i * 52
        parts.append(box(tx, 474, 46, 48, bg, st, rx=6, sw=2.0 if el == "Al" else 1.6))
        parts.append(txt(tx + 23, 506, el, size=20.5, weight="bold", fill=TR_TX if el == "Al" else BL_TX))

    for i, stp in enumerate(["Hom", "Hot", "Sol", "Age"]):
        tx = 310 + i * 52
        parts.append(box(tx, 474, 48, 48, SG_BG, SG_ST, rx=6, sw=1.6))
        parts.append(txt(tx + 24, 505, stp, size=17.5, weight="bold", fill=SG_TX))

    for i, tq in enumerate(["T₁", "…", "T₁₅"]):
        tx = 532 + i * 60
        parts.append(box(tx, 474, 52, 48, GR_BG, GR_ST, rx=6, sw=1.6))
        parts.append(txt(tx + 26, 505, tq, size=18.5, weight="bold", fill="#333333"))

    parts.append(curved_arrow("M 168 524 C 168 574, 326 578, 344 596", color=BL_ST, sw=2.3, head="arr_bl"))
    parts.append(curved_arrow("M 412 524 C 412 574, 382 578, 372 596", color=SG_ST, sw=2.3, head="arr_sg"))
    parts.append(curved_arrow("M 618 524 C 618 574, 404 584, 378 602", color=TR_ST, sw=2.3, head="arr_tr"))
    parts.append('<circle cx="358" cy="610" r="19" fill="#FFFFFF" stroke="#222222" stroke-width="2.1"/>')
    parts.append(txt(358, 619, "+", size=26, weight="bold", fill="#141414"))
    parts.append(curved_arrow("M 374 622 C 446 648, 508 672, 526 734", color="#222222", sw=2.2))

    # Real 5x5 Miedema Matrix (larger cells & 17.5 px numbers!)
    mx0, my0, cell = 72, 704, 49
    parts.append(txt(mx0 + 2.5 * cell, my0 - 38, f'Miedema ΔH{sub("mix")} (kJ mol{sup("−1")})', size=19.5, weight="bold", fill="#141414", raw=True))
    for j, e in enumerate(els_mat):
        parts.append(txt(mx0 + j * cell + cell / 2, my0 - 11, e, size=18.0, weight="bold", fill="#141414"))
    for i, e in enumerate(els_mat):
        parts.append(txt(mx0 - 10, my0 + i * cell + cell / 2 + 6, e, size=18.0, weight="bold", fill="#141414", anchor="end"))
        for j in range(5):
            v = int(dh_mat[i, j]); mag = min(abs(v) / 22.0, 1.0)
            if v == 0:
                fc, tc = "#F1F5F9", "#222222"
            elif mag >= 0.45:
                fc, tc = "#2D6CB4", "#FFFFFF"
            elif mag >= 0.25:
                fc, tc = "#6195CE", "#FFFFFF"
            else:
                fc, tc = "#B8D3EE", "#141414"
            cx, cy = mx0 + j * cell, my0 + i * cell
            parts.append(f'<rect x="{cx}" y="{cy}" width="{cell-2}" height="{cell-2}" fill="{fc}" stroke="#FFFFFF" stroke-width="1.5"/>')
            parts.append(txt(cx + (cell - 2) / 2, cy + (cell - 2) / 2 + 6, f"−{abs(v)}" if v < 0 else "0", size=17.5, weight="bold", fill=tc))

    # Connect Miedema matrix -> 3 clean encoding pills
    parts.append(arrow(mx0 + 5 * cell + 8, my0 + 2.5 * cell, 350, my0 + 2.5 * cell, color=BL_ST, sw=2.3, head="arr_bl"))
    parts.append(box(358, my0 + 32, 352, 60, BL_BG, BL_ST, rx=9, sw=1.8))
    parts.append(txt(534, my0 + 69, f'Softmax(QK{sup("T")}/√d + B) V', size=20.0, weight="bold", fill=BL_TX, raw=True))

    parts.append(box(358, my0 + 110, 352, 60, SG_BG, SG_ST, rx=9, sw=1.8))
    parts.append(txt(534, my0 + 147, "Process MPNN + GRU", size=20.5, weight="bold", fill=SG_TX))

    parts.append(box(358, my0 + 188, 352, 60, TR_BG, TR_ST, rx=9, sw=1.8))
    parts.append(txt(534, my0 + 225, f'Per-step ThermoPro-Eq (pf{sub("8")})', size=19.0, weight="bold", fill=TR_TX, raw=True))

    # ---
    # ROW 2 RIGHT (c): Unified ThermoPro Backbone & Thermal Envelope Gate
    # ---
    parts.append(txt(746, 392, "c", size=46, weight="bold", fill="#000000", anchor="start"))
    parts.append(txt(1118, 392, "Unified ThermoPro architecture & physics", size=25.5, weight="bold", fill="#141414"))

    bx, bw = 1022, 352
    parts.append(box(bx, 438, bw, 68, BL_BG, BL_ST, rx=9, sw=1.8))
    parts.append(txt(bx + bw / 2, 469, "Graph Transformer (×4)", size=21.0, weight="bold", fill=BL_TX))
    parts.append(txt(bx + bw / 2, 494, "8 heads · d = 224 · Miedema", size=17.5, fill="#222222"))

    parts.append(arrow(bx + bw / 2, 506, bx + bw / 2, 536, sw=2.2))
    parts.append(box(bx, 540, bw, 56, BL_BG, BL_ST, rx=9, sw=1.8))
    parts.append(txt(bx + bw / 2, 575, "T-Query Cross-Attn (×2)", size=21.0, weight="bold", fill=BL_TX))

    # Right Stage-1 bracket
    parts.append('<path d="M 1384 438 L 1396 438 L 1396 596 L 1384 596" fill="none" stroke="#1D5FA7" stroke-width="2.1"/>')
    parts.append(txt(1404, 512, "3.37M", size=19.0, weight="bold", fill=BL_TX, anchor="start"))
    parts.append(txt(1404, 536, "frozen", size=17.0, fill="#444444", anchor="start"))

    parts.append(arrow(bx + bw / 2, 596, bx + bw / 2, 646, sw=2.3))
    parts.append(txt(bx + bw / 2 + 12, 628, "53-d + per-step", size=17.0, style="italic", fill="#444444", anchor="start"))

    parts.append(box(bx, 650, bw, 74, SG_BG, SG_ST, rx=9, sw=1.8))
    parts.append(txt(bx + bw / 2, 683, "K = 16 BatchEnsemble", size=21.0, weight="bold", fill=SG_TX))
    parts.append(txt(bx + bw / 2, 710, "PLE/Fourier + gates + MoE", size=17.5, fill="#222222"))

    # Right Stage-2 bracket
    parts.append('<path d="M 1384 650 L 1396 650 L 1396 724 L 1384 724" fill="none" stroke="#1B8A6B" stroke-width="2.1"/>')
    parts.append(txt(1404, 684, "1.08M", size=19.0, weight="bold", fill=SG_TX, anchor="start"))
    parts.append(txt(1404, 708, "train", size=17.0, fill="#444444", anchor="start"))

    parts.append(arrow(bx + bw / 2, 724, bx + bw / 2, 762, sw=2.3))

    parts.append(box(bx, 766, bw, 74, TR_BG, TR_ST, rx=9, sw=1.8))
    parts.append(txt(bx + bw / 2, 799, "Constitutive Physics", size=21.0, weight="bold", fill=TR_TX))
    parts.append(txt(bx + bw / 2, 826, "Hall–Petch · Gate · UTS ≥ YS", size=17.5, fill="#222222"))

    # Left visual inset inside Panel c: Envelope Gate + Softening Curves (BIGGER + CLEARER!)
    gx, gy, gw, gh = 768, 534, 214, 206
    parts.append(txt(gx + gw / 2, gy - 14, "Thermal envelope gate", size=19.5, weight="bold", fill="#141414"))
    def sx_e(t): return gx + t / 900.0 * gw
    def sy_e(v): return gy + gh - v * gh
    parts.append(f'<rect x="{gx}" y="{gy}" width="{sx_e(350)-gx:.1f}" height="{gh}" fill="#EEF4FA" stroke="none"/>')
    parts.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="none" stroke="#000000" stroke-width="1.6"/>')
    parts.append(f'<line x1="{sx_e(350):.1f}" y1="{gy}" x2="{sx_e(350):.1f}" y2="{gy+gh}" stroke="#6E7681" stroke-width="1.5" stroke-dasharray="5,3"/>')

    Ts = np.linspace(25.0, 900.0, 80)
    g_data = 1.0 / (1.0 + np.exp(-6.0 * (350.0 - Ts) / 90.0))
    tau = np.maximum(0.0, (Ts + 273.15) / 1700.0 - 298.15 / 1700.0)
    def psi(tc): return (1.0 + np.exp(-5.5 * tc)) / (1.0 + np.exp(5.5 * (tau - tc)))
    for vals, col, dash in [(g_data, "#6E7681", "5,3"), (psi(0.41), TR_ST, ""), (psi(0.41 + 0.08 * 0.45 * 0.85), SG_ST, "")]:
        pts = " ".join(f"{sx_e(t):.1f},{sy_e(v):.1f}" for t, v in zip(Ts, vals))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.8"{da}/>')

    parts.append(txt(gx + 42, gy + 44, "≤350°C", size=16.0, weight="bold", fill=BL_TX))
    parts.append(txt(gx + gw - 58, gy + 28, "≥450°C", size=16.0, weight="bold", fill=TR_TX))
    parts.append(txt(gx + 34, gy + gh - 24, "g(T)", size=16.5, weight="bold", fill="#444444"))
    parts.append(txt(gx + gw - 46, gy + gh - 70, f'ψ{sub("lat")}(τ)', size=17.5, weight="bold", fill=SG_TX, raw=True))
    parts.append(txt(gx + gw / 2, gy + gh + 28, "Test T (°C)", size=18.0, weight="bold", fill="#222222"))

    parts.append(curved_arrow(f"M {gx+gw} {gy+gh-28} C {gx+gw+18} {gy+gh-28}, {bx-20} 802, {bx-4} 802", color=TR_ST, sw=2.3, head="arr_tr"))

    # Output split arrows to 2 bold bottom pills
    parts.append(curved_arrow(f"M {bx+bw/2-24} 840 C {bx+bw/2-80} 888, 932 890, 912 918", color=BL_ST, sw=2.4, head="arr_bl"))
    parts.append(curved_arrow(f"M {bx+bw/2+24} 840 C {bx+bw/2+70} 888, 1252 890, 1272 918", color=SG_ST, sw=2.4, head="arr_sg"))

    parts.append(box(756, 922, 336, 62, BL_BG, BL_ST, rx=9, sw=1.8))
    parts.append(txt(924, 960, f'8 Phases · G{sub("m")} · T{sub("sol")}/T{sub("sv")}', size=20.0, weight="bold", fill=BL_TX, raw=True))

    parts.append(box(1110, 922, 338, 62, SG_BG, SG_ST, rx=9, sw=1.8))
    parts.append(txt(1279, 960, "YS · UTS ≥ YS · EL · 90% PI", size=20.0, weight="bold", fill=SG_TX))

    # Bottom concise legend strip (large readable labels!)
    pills = [
        (748, BL_BG, BL_ST, "1", "ThermoPro-Eq (Pretrain)"),
        (1038, SG_BG, SG_ST, "2", "ThermoPro (Process)"),
        (1312, TR_BG, TR_ST, "V", "PyCalphad"),
    ]
    for px, pbg, pst, ch, plbl in pills:
        parts.append(box(px, 1026, 32, 32, pbg, pst, rx=16, sw=1.6))
        parts.append(txt(px + 16, 1049, ch, size=18.0, weight="bold", fill=pst))
        parts.append(txt(px + 42, 1049, plbl, size=18.0, weight="bold", fill="#333333", anchor="start"))

    parts.append("</svg>")
    return "\n".join(parts)


def main():
    svg_str = build_svg()
    svg_p = OUT_FIG / "Fig1_architecture_overview.svg"
    svg_p.write_text(svg_str, encoding="utf-8")

    html_p = OUT_FIG / "_tmp_fig1.html"
    html_p.write_text(
        f'<!DOCTYPE html><html><head><style>@page{{size:1480px 1120px;margin:0;}}body{{margin:0;padding:0;background:#fff;}}</style></head><body>{svg_str}</body></html>',
        encoding="utf-8",
    )
    png_p = OUT_FIG / "Fig1_architecture_overview.png"
    pdf_p = OUT_FIG / "Fig1_architecture_overview.pdf"

    tmp_prof = Path(tempfile.mkdtemp(prefix="fig1_edge_"))
    try:
        subprocess.run([
            str(EDGE), "--headless", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
            "--disable-extensions", "--disable-background-networking", "--virtual-time-budget=2000",
            f"--user-data-dir={tmp_prof}", "--window-size=1480,1120", "--force-device-scale-factor=3",
            f"--screenshot={png_p}", html_p.as_uri(),
        ], check=True, timeout=25)
        subprocess.run([
            str(EDGE), "--headless", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
            "--disable-extensions", "--disable-background-networking", "--virtual-time-budget=2000",
            f"--user-data-dir={tmp_prof}", f"--print-to-pdf={pdf_p}", html_p.as_uri(),
        ], check=True, timeout=25)
    finally:
        shutil.rmtree(tmp_prof, ignore_errors=True)
        html_p.unlink(missing_ok=True)

    from PIL import Image
    im = Image.open(png_p)
    im.save(png_p, dpi=(600, 600))
    print(f"[SAVED] {png_p} ({im.size}, 600 DPI) + {pdf_p} + {svg_p}")


if __name__ == "__main__":
    main()
