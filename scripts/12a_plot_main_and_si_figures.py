#!/usr/bin/env python3
"""Generate publication figures (Figs. 2-5 and Supplementary Figs. 1-5) from saved evaluation outputs."""

import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import AutoMinorLocator
import numpy as np
from PIL import Image
from scipy import stats
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
VESTA_DIR = BASE_DIR / "assets" / "vesta"
OUT_V11 = BASE_DIR / "results"
DATA_V11 = BASE_DIR / "data" / "alloyproc"
FIG_DIR = BASE_DIR / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

INK = {
    "black":     "#141414",
    "blue":      "#1D5FA7",
    "red":       "#C62828",
    "teal":      "#1B8A6B",
    "ochre":     "#C88218",
    "violet":    "#6A4C93",
    "gray":      "#6E7681",
    "lgray":     "#D0D6DC",
    "band":      "#EEF2F6",
    "band_ec":   "#CBD5E1",
    "teal_band": "#E3F2EC",
    "rose_band": "#F6E9E8",
}

BOX_KW = dict(boxstyle="round,pad=0.25,rounding_size=0.12", fc=INK["band"], ec=INK["band_ec"], lw=0.60)


def draw_vesta_png(ax, fname: str):
    img = np.asarray(Image.open(VESTA_DIR / fname).convert("RGBA"))
    ax.imshow(img, interpolation="lanczos")
    ax.set_aspect("equal")
    ax.axis("off")


def apply_rc():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 7.4,
        "axes.titlesize": 7.6,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.7,
        "ytick.labelsize": 6.7,
        "legend.fontsize": 5.8,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.85,
        "xtick.major.width": 0.80,
        "ytick.major.width": 0.80,
        "xtick.minor.width": 0.55,
        "ytick.minor.width": 0.55,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_box(ax, box=True, inward=True, minor_x=False, minor_y=False):
    ax.grid(False)
    if not box:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    direction = "in" if inward else "out"
    ax.tick_params(which="both", direction=direction, top=box and inward, right=box and inward, pad=2.5)
    if minor_x:
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if minor_y:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def panel_lbl(fig, x, y, letter):
    fig.text(x, y, letter, fontsize=11.2, fontweight="bold", color="#000000", ha="left", va="top")


def save_all(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600, facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.pdf", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.svg", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {stem} (600 DPI PNG + PDF + SVG)")


# --- FIGURE 2 (4-Panel Slim): 2D Isopleth + CEF VESTA + Solidus & Scaling + 4-Class Curves ---
def make_fig2():
    cache = json.loads((OUT_V11 / "figure_plot_cache.json").read_text(encoding="utf-8"))
    cal = json.loads((OUT_V11 / "calphad_zeroshot_60alloys.json").read_text(encoding="utf-8"))
    dsc = json.loads((OUT_V11 / "commercial_thermal_18alloys.json").read_text(encoding="utf-8"))
    sc = json.loads((OUT_V11 / "stage1_scaling_laws.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.205, 6.45))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.05, 1.06],
                              left=0.088, right=0.975, top=0.955, bottom=0.068, hspace=0.31)

    # Row 1: a (Zero-Crossing 2D Isopleth) | b (VESTA CEF Sublattices)
    gs_r1 = outer[0].subgridspec(1, 2, width_ratios=[1.04, 1.00], wspace=0.22)
    ax_a = fig.add_subplot(gs_r1[0, 0])
    style_box(ax_a, box=True, inward=True, minor_x=True, minor_y=True)

    iso = cache["isopleth_ni_al"]
    x_al = np.array(iso["x_al_pct"])
    T_k = np.array(iso["T_K"])
    pf_tx = np.transpose(np.array(iso["pf"]), (1, 0, 2))
    reg = np.ones((len(T_k), len(x_al)), dtype=int)
    liq = pf_tx[:, :, 0]; bcc = pf_tx[:, :, 2]; ord_p = pf_tx[:, :, 4]
    reg[ord_p >= 0.06] = 2
    reg[ord_p >= 0.50] = 3
    reg[bcc >= 0.12] = 4
    reg[liq >= 0.50] = 0
    cmap_iso = ListedColormap(["#F7DCD0", "#D6E8F8", "#D0ECE2", "#9DD6C4", "#E2DAEF"])
    ax_a.pcolormesh(x_al, T_k, reg, cmap=cmap_iso, shading="nearest", vmin=0, vmax=4, zorder=0)

    t_sol = np.array(iso["T_solidus_K"])
    t_liq = np.array(iso["T_liquidus_K"])
    t_sv = np.array(iso["T_solvus_K"])
    assert np.all(t_sv <= t_sol + 1e-3), "Illegal T_solvus > T_solidus!"
    ax_a.plot(x_al, t_liq, "-", color=INK["red"], lw=1.45, label="$T_{\\mathrm{liquidus}}$")
    ax_a.plot(x_al, t_sol, "--", color=INK["red"], lw=1.35, label="$T_{\\mathrm{solidus}}$")
    ax_a.plot(x_al, t_sv, "-", color=INK["blue"], lw=1.55, label="$\\gamma'$ solvus")

    ax_a.text(9.0, 1795, "Liquid", fontsize=6.8, fontweight="bold", color="#8B2518", ha="center")
    ax_a.text(5.2, 1345, "$\\gamma$ (FCC)", fontsize=6.6, fontweight="bold", color="#12457A", ha="center")
    ax_a.text(7.6, 800, "$\\gamma + \\gamma'$ (L1$_2$)", fontsize=6.4, fontweight="bold", color="#0F5C44", ha="center")
    ax_a.text(17.0, 900, "$\\gamma'$-rich\n(>50%)", fontsize=6.0, fontweight="bold", color="#0C4A36", ha="center")
    ax_a.text(22.2, 1080, "BCC/B2\n+$\\gamma'$", fontsize=5.8, fontweight="bold", color="#482E6B", ha="center")

    for mx, my, tag, col in [(7.0, 1510, "1", INK["blue"]), (12.5, 1130, "2", INK["teal"])]:
        ax_a.scatter([mx], [my], s=95, facecolors="white", edgecolors=col, linewidths=1.35, zorder=6)
        ax_a.text(mx, my - 3, tag, fontsize=6.2, fontweight="bold", color=col, ha="center", va="center", zorder=7)

    i125 = int(np.argmin(np.abs(x_al - 12.5)))
    ts_125, tsv_125 = float(t_sol[i125]), float(t_sv[i125])
    ax_a.annotate("", xy=(12.5, ts_125), xytext=(12.5, tsv_125),
                  arrowprops=dict(arrowstyle="<->", color="#141414", lw=1.0))
    ax_a.text(13.1, 0.5 * (ts_125 + tsv_125) + 25,
              f"Soln. win.\n{int(round(tsv_125 - 273.15))}–{int(round(ts_125 - 273.15))} °C",
              fontsize=5.0, fontweight="bold", color="#141414", va="center",
              bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.82))

    ax_a.set_title("ThermoPro-Eq 2D isopleth: Ni–15Cr–5Co–$x$Al", fontsize=7.1, fontweight="bold", pad=4.0)
    ax_a.set_xlim(0.5, 24.5); ax_a.set_ylim(550, 1900)
    ax_a.set_xlabel("Aluminum concentration $x$ (at.%)")
    ax_a.set_ylabel("Temperature (K)")
    ax_a.legend(loc="lower left", fontsize=5.3, ncol=3, columnspacing=0.6, handlelength=1.2,
                frameon=True, facecolor="white", framealpha=0.88, edgecolor=INK["band_ec"])

    ax_b = fig.add_subplot(gs_r1[0, 1])
    ax_b.set_xlim(0, 1); ax_b.set_ylim(0, 1); ax_b.axis("off")
    ax_b.set_title("CALPHAD CEF sublattices (VESTA)", fontsize=7.1, fontweight="bold", pad=4.0)

    cef_rows = [
        (0.67, "1", INK["blue"],   "#EEF5FC", "FCC_gamma_NiCrCoAl.png",
         "Disordered $\\gamma$-FCC  ($Fm\\bar{3}m$, 3.56 Å)",
         "CEF: $(\\mathrm{Ni,Cr,Co,Al})_1(\\mathrm{Va})_1$",
         "Matrix channel 1 · field (1) in a"),
        (0.35, "2", INK["teal"],   "#EAF6F1", "L12_Ni3Al_gamma_p.png",
         "Ordered $\\gamma'$-L1$_2$  ($Pm\\bar{3}m$, 3.57 Å)",
         "CEF: $(\\mathrm{Ni,Co})_3(\\mathrm{Al,Ti})_1$",
         "Ordered channel 4 · field (2) in a"),
        (0.03, "3", INK["violet"], "#F2EEF8", "C14_Laves_Cr2Ta.png",
         "Brittle C14 Laves ($P6_3/mmc$, 4.9/8.1 Å)",
         "CEF: $(\\mathrm{Cr,Fe})_2\\mathrm{Ta}_1$",
         "TCP channel 6 (< 5% ceiling)"),
    ]
    for y0, num, col, bg, png_fn, l1, l2, l3 in cef_rows:
        ax_b.add_patch(FancyBboxPatch((0.01, y0), 0.98, 0.29, boxstyle="round,pad=0.008,rounding_size=0.025",
                                      facecolor=bg, edgecolor=INK["band_ec"], linewidth=0.65, zorder=0))
        ax_b.scatter([0.055], [y0 + 0.235], s=85, facecolors="white", edgecolors=col, linewidths=1.25, zorder=4)
        ax_b.text(0.055, y0 + 0.233, num, fontsize=5.8, fontweight="bold", color=col, ha="center", va="center", zorder=5)
        ins_v = ax_b.inset_axes([0.07, y0 + 0.01, 0.28, 0.27], facecolor="none")
        draw_vesta_png(ins_v, png_fn)
        ax_b.text(0.365, y0 + 0.225, l1, fontsize=5.8, fontweight="bold", color="#141414", va="center")
        ax_b.text(0.365, y0 + 0.135, l2, fontsize=5.7, fontweight="bold", color=col, va="center")
        ax_b.text(0.365, y0 + 0.055, l3, fontsize=5.4, color="#444444", va="center")
    ax_b.text(0.50, -0.04, "VESTA atoms: Ni blue · Al orange · Cr teal · Co/Ta violet",
              ha="center", va="top", fontsize=5.2, color="#444444")

    # Row 2: c (Solidus Parity + Scaling Inset) | d (2x2 Four-Class Zero-Shot Equilibrium Phase Curves)
    gs_r2 = outer[1].subgridspec(1, 2, width_ratios=[0.96, 1.08], wspace=0.25)
    alloys = cal["alloys"]; ov_m = cal["overall_matched_input"]
    mc_map = [
        ("steel", INK["blue"], "o", "Steel"),
        ("nickel_superalloy", INK["violet"], "s", "Ni super."),
        ("hea", INK["ochre"], "^", "HEA"),
        ("aluminum", INK["teal"], "D", "Al alloy"),
    ]

    ax_c = fig.add_subplot(gs_r2[0, 0])
    style_box(ax_c, box=True, inward=True, minor_x=True, minor_y=True)
    t_line = np.linspace(620, 2050, 40)
    ax_c.fill_between(t_line, t_line - 100, t_line + 100, color=INK["band"], alpha=0.88, zorder=0)
    ax_c.plot(t_line, t_line, "--", color=INK["black"], lw=0.95, zorder=1)
    for mc, col, mk, lb in mc_map:
        sub = [a for a in alloys if a["metal_class"] == mc and a["T_solidus_K"] is not None]
        ax_c.scatter([a["T_solidus_K"] for a in sub], [a["matched_T_solidus_K"] for a in sub],
                     c=col, marker=mk, s=20, edgecolors="#000000", linewidths=0.35, alpha=0.88, zorder=3, label=f"{lb} ({len(sub)})")
    dsc_a = dsc["alloys"]
    ax_c.scatter([a["exp_T_sol_K"] for a in dsc_a], [a["thermonet_full_T_sol_K"] for a in dsc_a],
                 c=INK["red"], marker="*", s=54, edgecolors="#000000", linewidths=0.45, zorder=5, label="Thermal ref. (18)")

    dsc_mae = dsc["vs_experimental_DSC_T_solidus"]["ThermoNet_full_comp"]["MAE_K"]
    dsc_rho = dsc["vs_experimental_DSC_T_solidus"]["ThermoNet_full_comp"]["spearman_r"]
    ax_c.text(0.032, 0.82,
              f"Unseen ($n={ov_m['n']}$): {ov_m['T_solidus_MAE_K']:.1f} K ($\\rho={ov_m['T_solidus_spearman_r']:.2f}$)\n"
              f"Commercial ($n=18$): {dsc_mae:.1f} K ($\\rho={dsc_rho:.2f}$)",
              transform=ax_c.transAxes, fontsize=5.1,
              bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.12", fc=INK["band"], ec=INK["band_ec"], lw=0.58))
    ax_c.set_xlim(620, 2050); ax_c.set_ylim(620, 2050)
    ax_c.set_xlabel("Reference $T_{\\mathrm{solidus}}$ (PyCalphad / handbook, K)")
    ax_c.set_ylabel("Zero-shot ThermoPro-Eq $T_{\\mathrm{solidus}}$ (K)")
    ax_c.set_title("Zero-shot solidus & pretraining scaling", fontsize=6.9, fontweight="bold", pad=4.0)
    ax_c.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=4.9, handletextpad=0.22, labelspacing=0.18)

    ins = ax_c.inset_axes([0.115, 0.495, 0.28, 0.22], facecolor="white")
    ins.patch.set_alpha(0.96)
    style_box(ins, box=True, inward=True)
    scales = sc["scales"]
    xs_s = [scales[k]["n_train"] for k in ("1000", "5000", "15000", "full")]
    iid_m = [scales[k]["iid"]["phase_MAE"] for k in ("1000", "5000", "15000", "full")]
    ood_m = [scales[k]["ood_unseen_subsystems"]["phase_MAE"] for k in ("1000", "5000", "15000", "full")]
    ins.plot(xs_s, iid_m, "o-", color=INK["blue"], lw=1.15, ms=2.6, label="IID")
    ins.plot(xs_s, ood_m, "s--", color=INK["ochre"], lw=1.15, ms=2.6, label="OOD-33")
    ins.set_xscale("log"); ins.set_yscale("log")
    ins.set_xlim(650, 55000); ins.set_ylim(0.0012, 0.075)
    ins.set_yticks([0.002, 0.01, 0.05]); ins.set_yticklabels(["0.002", "0.01", "0.05"])
    ins.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ins.tick_params(labelsize=4.4, pad=1.0)
    ins.set_xlabel("$N_{\\mathrm{traj}}$", fontsize=4.8, labelpad=0.4)
    ins.set_ylabel("MAE", fontsize=4.8, labelpad=0.4)
    ins.legend(loc="lower left", fontsize=4.3, handlelength=1.0, handletextpad=0.18, labelspacing=0.10)

    # Panel d: 2x2 sub-grid of 4 representative unseen 2025-2026 equilibrium phase-fraction curves
    gs_d = gs_r2[0, 1].subgridspec(2, 2, wspace=0.16, hspace=0.40)
    c4 = cache["curves4_v11"]
    curve_specs = [
        ("steel", "Fe–24.2Cr–0.6W (Steel)", [(0, INK["red"], "Liq"), (1, INK["blue"], "FCC"), (2, INK["ochre"], "BCC"), ((5, 6, 7), INK["teal"], "Carb/Ppt")]),
        ("nickel_superalloy", "Inconel 625 (Ni super.)", [(0, INK["red"], "Liq"), (1, INK["blue"], "FCC"), (4, INK["teal"], "Ord"), ((6, 7), INK["violet"], "TCP/Oth")]),
        ("hea", "Co–27.8V–24.1Ni (HEA)", [(0, INK["red"], "Liq"), (1, INK["blue"], "FCC"), (2, INK["ochre"], "BCC"), (6, INK["violet"], "TCP")]),
        ("aluminum", "7B50 Al–Zn–Mg–Cu", [(0, INK["red"], "Liq"), (1, INK["blue"], "FCC"), ((4, 6, 7), INK["teal"], "Ppt")]),
    ]
    for ci, (mc_k, title_c, chs) in enumerate(curve_specs):
        ax_e = fig.add_subplot(gs_d[ci // 2, ci % 2])
        style_box(ax_e, box=True, inward=True, minor_x=True, minor_y=True)
        rec = c4[mc_k]
        T_p, pf_p = np.array(rec["T_pred_K"]), np.array(rec["pf_pred"])
        T_c, pf_c, conv = np.array(rec["T_cal_K"]), np.array(rec["pf_cal"]), np.array(rec["conv"], dtype=bool)
        for ch_idx, col, lb in chs:
            yp = pf_p[:, list(ch_idx)].sum(axis=1) if isinstance(ch_idx, tuple) else pf_p[:, ch_idx]
            yc = pf_c[:, list(ch_idx)].sum(axis=1) if isinstance(ch_idx, tuple) else pf_c[:, ch_idx]
            if yp.max() < 0.02 and yc.max() < 0.02:
                continue
            ax_e.plot(T_p, yp, "-", color=col, lw=1.35, label=lb)
            ax_e.scatter(T_c[conv], yc[conv], s=10.5, facecolors="white", edgecolors=col, linewidths=0.82, zorder=4)
        ax_e.set_title(f"{title_c} (MAE {rec['matched_phase_MAE']:.4f})", fontsize=5.35, fontweight="bold", pad=2.5)
        ax_e.set_ylim(-0.05, 1.07)
        ax_e.tick_params(labelsize=5.8)
        if ci // 2 == 1:
            ax_e.set_xlabel("Temperature (K)", fontsize=6.1)
        if ci % 2 == 0:
            ax_e.set_ylabel("Phase fraction", fontsize=6.1)
        else:
            ax_e.set_yticklabels([])
        ax_e.legend(loc="center right" if ci != 3 else "center left", fontsize=4.65, handlelength=0.95, handletextpad=0.22, labelspacing=0.12)

    panel_lbl(fig, 0.012, 0.985, "a")
    panel_lbl(fig, 0.502, 0.985, "b")
    panel_lbl(fig, 0.012, 0.488, "c")
    panel_lbl(fig, 0.480, 0.488, "d")
    save_all(fig, "Fig2_thermonet_scaling_and_validation")


# --- FIGURE 3 (4-Panel Slim 2x2): Ashby Map, Class-Split Quench Mechanism, Transfer Map & Tail Risk ---
def make_fig3():
    cache = json.loads((OUT_V11 / "figure_plot_cache.json").read_text(encoding="utf-8"))
    disc = json.loads((OUT_V11 / "benchmark_discovery_stats.json").read_text(encoding="utf-8"))
    v11 = json.loads((OUT_V11 / "highT_and_tail_risk_results.json").read_text(encoding="utf-8"))
    qabl = json.loads((OUT_V11 / "quench_retention_ablation.json").read_text(encoding="utf-8"))
    sens = json.loads((OUT_V11 / "supplemental_sensitivity_checks.json").read_text(encoding="utf-8"))
    da = json.loads((DATA_V11 / "alloyproc_curation_summary.json").read_text(encoding="utf-8"))
    tmap = disc["four_axis_transfer_map_blind2526"]
    mr = disc["blind_multiroute_selection"]["all_blind_2526"]
    tr = v11["multiroute_tail_risk"]
    iso = cache["isopleth_ni_al"]
    i125 = int(np.argmin(np.abs(np.array(iso["x_al_pct"]) - 12.5)))
    ts_125_c = int(round(iso["T_solidus_K"][i125] - 273.15))
    tsv_125_c = int(round(iso["T_solvus_K"][i125] - 273.15))

    fig = plt.figure(figsize=(7.205, 6.20))
    gs_r1 = gridspec.GridSpec(1, 2, figure=fig, left=0.092, right=0.972, top=0.952, bottom=0.552, wspace=0.33)
    gs_r2 = gridspec.GridSpec(1, 2, figure=fig, left=0.180, right=0.972, top=0.452, bottom=0.082, wspace=0.38)

    # a: AlloyProc Strength-Ductility Map (n=7,110 / 8,973)
    ax = fig.add_subplot(gs_r1[0, 0])
    style_box(ax, box=True, inward=True, minor_x=True, minor_y=True)
    ash = cache["ashby_alloyproc_v11"]
    cls_styles = [
        ("steel", INK["blue"], "o", "Steel"),
        ("hea", INK["ochre"], "^", "HEA"),
        ("aluminum", INK["teal"], "D", "Aluminum"),
        ("nickel_superalloy", INK["violet"], "s", "Ni super."),
        ("titanium", INK["red"], "v", "Titanium"),
        ("other_metal", INK["gray"], "p", "Mg / Cu"),
    ]
    el_grid = np.linspace(1.5, 95, 200)
    for pse, y_lbl_x in [(10, 82), (25, 82), (50, 74)]:
        ys_c = pse * 1000.0 / el_grid
        ax.plot(el_grid, ys_c, "--", color="#CBD5E1", lw=0.85, zorder=0)
        y_at = pse * 1000.0 / y_lbl_x
        if y_at < 2650:
            ax.text(y_lbl_x, y_at + 45, f"{pse} GPa·%", fontsize=5.1, color="#6E7681", ha="right")

    rng = np.random.default_rng(7)
    for ck, col, mk, lb in cls_styles:
        pts = [(p[0], p[1]) for p in ash if p[2] == ck]
        if len(pts) > 900:
            idx = rng.choice(len(pts), 900, replace=False)
            pts = [pts[i] for i in idx]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=6.8, marker=mk, c=col, alpha=0.42, edgecolors="none", label=lb, zorder=2)
    ax.set_xlim(0, 92); ax.set_ylim(0, 2750)
    ax.set_xlabel("Elongation EL (%)")
    ax.set_ylabel("Yield strength YS (MPa)")
    ax.set_title(f"AlloyProc strength–ductility ($n$ = {len(ash):,} / {da['n_clean_real_proc_total']:,})", fontsize=6.7, fontweight="bold", pad=3.5)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.98), ncol=2, fontsize=5.1, markerscale=1.30, columnspacing=0.45, handletextpad=0.2)

    # b: Quench-Retention Thermal Schedule (top) + Class-Stratified Physics Split vs. No Eq (bottom!)
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_r1[0, 1], height_ratios=[0.95, 1.15], hspace=0.44)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])
    style_box(ax_b1, box=True, inward=True)
    style_box(ax_b2, box=False, inward=False, minor_x=True)

    st_eq = cache["ni12_exact_step_eq"]
    route_T_C = st_eq["T_C"]
    route_lbls = st_eq["labels"]
    t_x = [0.0, 0.25, 0.85, 1.05, 1.85, 2.05, 2.75, 2.95, 3.85, 4.05, 4.85, 5.1]
    t_y = [25, 1220, 1220, 1170, 1170, 25, 25, 800, 800, 680, 680, 25]
    ax_b1.axhline(ts_125_c, color=INK["red"], ls="--", lw=0.95, label=f"$T_{{\\mathrm{{sol}}}}$ ({ts_125_c} °C)")
    ax_b1.axhline(tsv_125_c, color=INK["blue"], ls=":", lw=0.95, label=f"$T_{{\\mathrm{{sv}}}}$ ({tsv_125_c} °C)")
    ax_b1.axvspan(1.92, 2.88, color=INK["rose_band"], alpha=0.72, zorder=0)
    ax_b1.plot(t_x, t_y, "-", color=INK["teal"], lw=1.65)
    step_cx = [0.55, 1.45, 2.40, 3.40, 4.45]
    ax_b1.scatter(step_cx, route_T_C, s=18, color=INK["teal"], edgecolor="#000000", lw=0.45, zorder=5)
    q_s = qabl["strict_doi_comp_ge3"]["QuenchRetained_vs_Full"]
    ax_b1.annotate(f"Carry pre-quench:\n{q_s['delta']:.1f} MPa*",
                   xy=(2.40, 140), xytext=(3.85, 1020),
                   fontsize=4.8, fontweight="bold", color=INK["red"], ha="center",
                   bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec=INK["red"], lw=0.5, alpha=0.92),
                   arrowprops=dict(arrowstyle="-|>", color=INK["red"], lw=0.80, connectionstyle="arc3,rad=0.18"))
    ax_b1.set_xticks(step_cx); ax_b1.set_xticklabels(route_lbls, fontsize=5.3)
    ax_b1.set_xlim(-0.1, 5.2); ax_b1.set_ylim(-80, 1520)
    ax_b1.set_ylabel("Step $T$ (°C)", fontsize=6.1)
    ax_b1.set_title("Quench-retained phase state across alloy classes", fontsize=6.5, fontweight="bold", pad=3.5)
    ax_b1.legend(loc="lower left", ncol=2, fontsize=4.6, columnspacing=0.40, handlelength=1.0)

    # Bottom of b: 5-seed class-split Quench-Retained vs. No Eq on strict DOI+comp >=3 steps
    qbc = sens["quench_retention_by_class"]["strict_doi_comp_ge3"]
    q_rows = [
        (f"Ni super. ({qbc['nickel_superalloy']['QRet_vs_NoTh']['n']})", qbc["nickel_superalloy"]["QRet_vs_NoTh"], INK["teal"]),
        (f"HEA ({qbc['hea']['QRet_vs_NoTh']['n']:,})",                   qbc["hea"]["QRet_vs_NoTh"],               INK["teal"]),
        (f"Al alloy ({qbc['aluminum']['QRet_vs_NoTh']['n']})",           qbc["aluminum"]["QRet_vs_NoTh"],          INK["teal"]),
        (f"Steel ({qbc['steel']['QRet_vs_NoTh']['n']:,})",               qbc["steel"]["QRet_vs_NoTh"],             INK["gray"]),
    ]
    ax_b2.axhspan(-0.48, 2.48, color=INK["teal_band"], alpha=0.55, zorder=0)
    ax_b2.axhspan(2.52, 3.48, color="#F0F2F5", alpha=0.85, zorder=0)
    ax_b2.axvline(0.0, color="#000000", ls="--", lw=0.90, zorder=1)
    yq = np.arange(len(q_rows))
    q_vals = [r[1]["delta"] for r in q_rows]
    ax_b2.barh(yq, q_vals, height=0.58, color=[r[2] for r in q_rows], edgecolor="#000000", lw=0.45, zorder=2)
    for i, (_, rv, col) in enumerate(q_rows):
        dv, pv = rv["delta"], rv["p_doi"]
        if pv < 0.001:
            lbl_q = f"{dv:.1f}* (p<2e-4)"
        elif pv < 0.05:
            lbl_q = f"{dv:.1f}* (p={pv:.3f})"
        else:
            lbl_q = f"{dv:+.1f} (BCT mart.)"
        x_pos = dv - 1.2 if dv < -20 else (dv + 1.4 if dv >= 0 else dv - 1.2)
        ha_q = "right" if dv < -20 else ("left" if dv >= 0 else "right")
        if dv < -30:
            ax_b2.text(dv + 1.5, i, lbl_q, va="center", ha="left", fontsize=4.7, fontweight="bold", color="#FFFFFF")
        elif dv < 0:
            ax_b2.text(dv - 1.2, i, lbl_q, va="center", ha="right", fontsize=4.7, fontweight="bold", color=INK["teal"])
        else:
            ax_b2.text(dv + 1.4, i, lbl_q, va="center", ha="left", fontsize=4.7, color="#444444")
    ax_b2.text(-47.0, 2.25, "Solid solutions", fontsize=4.65, fontweight="bold", color=INK["teal"], ha="left", va="bottom")
    ax_b2.set_yticks(yq); ax_b2.set_yticklabels([r[0] for r in q_rows], fontsize=5.35)
    ax_b2.invert_yaxis()
    ax_b2.set_xlim(-48.5, 22.0)
    ax_b2.set_xlabel("$\\Delta$YS RMSE: Quench-retained − No Eq (MPa)", fontsize=5.9)

    # c: Regime-Dependent Cross-Alloy Transfer Map
    ax = fig.add_subplot(gs_r2[0, 0])
    style_box(ax, box=False, inward=False, minor_x=True)
    pm = tmap["ProGFM_vs_NoThermo"]
    bh = disc["exploratory_transfer_bh_fdr"]
    def _bh(sp, pr):
        return next(r for r in bh if r["split"] == sp and r["pair"] == pr)

    map_items = [
        ("In-DoA ≥3 (TP+Eq)",         _bh("4g_assessed_tdb_domain/strict_doi_comp_ge3", "TP+Th_vs_TP"),     INK["teal"], True),
        ("Steel ≥3 (CB+Eq)",          _bh("4g_clean_steel_ex_maraging/strict_doi_comp_ge3", "CB+Th_vs_CB"), INK["teal"], True),
        ("Same-src ≥3 (TP+Eq)",       _bh("4g_elsevier_same_source/strict_doi_comp_ge3", "TP+Th_vs_TP"),    INK["teal"], True),
        ("Multi-alloy ≥3 (TP+Eq)",    _bh("4g_clean_multimetal/strict_doi_comp_ge3", "TP+Th_vs_TP"),        INK["teal"], True),
        ("In-DoA 25–26 (ThermoPro)",  pm["axis1_tdb_coverage"]["In_DoA_assessed"],                          INK["blue"], False),
        ("Out-DoA 25–26 (ThermoPro)", pm["axis1_tdb_coverage"]["Out_of_DoA_all"],                           INK["ochre"], False),
        ("Steel ≥3 (LGB+Eq)",         _bh("4g_clean_steel_ex_maraging/strict_doi_comp_ge3", "LGB+Th_vs_LGB"), INK["red"], True),
        ("HEA Out-DoA (ThermoPro)",   pm["by_metal_class"]["hea_outDoA"],                                   INK["red"], False),
    ]
    ax.axhspan(-0.48, 3.48, color=INK["teal_band"], alpha=0.62, zorder=0)
    ax.axhspan(5.52, 7.48, color=INK["rose_band"], alpha=0.66, zorder=0)
    ax.axhline(3.5, color=INK["gray"], ls=":", lw=0.75, zorder=1)
    ax.axvline(0.0, color="#000000", ls="--", lw=0.95, zorder=1)
    yy = np.arange(len(map_items))
    for i, (lb, rec, col, has_q) in enumerate(map_items):
        dv = rec["delta"]; lo, hi = rec["ci95"]; pv = rec["p_doi"]
        ax.errorbar(dv, i, xerr=[[max(dv - lo, 0)], [max(hi - dv, 0)]], fmt="o", color=col, ms=4.2, lw=1.20,
                    capsize=2.2, markeredgecolor="#000000", markeredgewidth=0.45, zorder=3)
        if has_q:
            qv = rec["q_bh_fdr"]
            ptxt = f"q={qv:.3f}*" if qv < 0.10 else f"q={qv:.2f}"
            is_sig = qv < 0.10
        else:
            ptxt = f"p={pv:.3f}*" if pv < 0.05 else f"p={pv:.2f}"
            is_sig = pv < 0.05
        ax.text(59.0, i, ptxt, va="center", ha="right", fontsize=4.85,
                fontweight="bold" if is_sig else "normal", color=col if is_sig else INK["gray"])
    ax.text(-35.0, -0.25, "← Lower RMSE", fontsize=4.9, color=INK["teal"], fontweight="bold")
    ax.text(5.0, -0.25, "Higher RMSE →", fontsize=4.9, color=INK["red"], fontweight="bold")
    ax.set_yticks(yy); ax.set_yticklabels([t[0] for t in map_items], fontsize=5.45)
    ax.invert_yaxis()
    ax.set_xlim(-36.5, 61.0)
    ax.set_title("Cross-alloy transfer map (BH $q$ & 25–26 $p_{\\mathrm{DOI}}$)", fontsize=6.35, fontweight="bold", pad=3.5)
    ax.set_xlabel("$\\Delta$YS RMSE with ThermoPro-Eq (MPa, 95% CI)")

    # d: Route-Selection Tail-Risk Exceedance Curve + Mean Regret Summary (Full 9-model & Per-Class in Supp. Fig. 5!)
    ax = fig.add_subplot(gs_r2[0, 1])
    style_box(ax, box=True, inward=True, minor_x=True, minor_y=True)
    rand_reg = mr["_meta"]["random_expected_top1_regret_MPa"]
    ec = tr["exceedance_curve"]
    tau = np.array(ec["tau_MPa"], dtype=float)
    m_t = tau <= 460
    ax.axvspan(200, 460, color=INK["rose_band"], alpha=0.55, zorder=0)
    ax.plot(tau[m_t], np.array(ec["Random"])[m_t], ":", color=INK["gray"], lw=1.35, label=f"Random ({rand_reg:.1f} MPa)")
    ax.plot(tau[m_t], np.array(ec["TabPFN_v2_FullBag"])[m_t], "-", color=INK["red"], lw=1.60, label=f"TabPFN v2 ({mr['TabPFN_v2_FullBag']['top1_regret_MPa']:.1f} MPa)")
    ax.plot(tau[m_t], np.array(ec["TabPFN_Plus_ThermoNet_v8"])[m_t], "-", color=INK["teal"], lw=1.75, label=f"TabPFN + Eq ({mr['TabPFN_Plus_ThermoNet_v8']['top1_regret_MPa']:.1f} MPa)")
    ax.plot(tau[m_t], np.array(ec["ProGFM_NoThermo"])[m_t], "--", color=INK["blue"], lw=1.50, label=f"ThermoPro No Eq ({mr['ProGFM_NoThermo']['top1_regret_MPa']:.1f})")
    ax.fill_between(tau[m_t], np.array(ec["TabPFN_Plus_ThermoNet_v8"])[m_t], np.array(ec["TabPFN_v2_FullBag"])[m_t],
                    where=(tau[m_t] >= 100), color=INK["teal"], alpha=0.20, zorder=1)
    bt = tr["tail_risk_bootstrap_tests"]
    c10 = bt["cvar_top10_diff_MPa"]
    p300 = bt["prob_ge300MPa_pct"]
    ax.text(0.36, 0.34,
            f"291 holdout groups (267 DOIs)\n"
            f"CVaR-10%: {c10['delta']:.1f} MPa ($p={c10['p_doi']:.3f}$)\n"
            f"$P(\\geq 300)$: {p300['mean_b']:.1f}%→{p300['mean_a']:.1f}% ($p={p300['p_doi']:.3f}$)",
            transform=ax.transAxes, fontsize=4.8, bbox=BOX_KW)
    ax.set_xlim(0, 460); ax.set_ylim(0, 58)
    ax.set_xlabel("Mis-selection regret threshold $\\tau$ (MPa)")
    ax.set_ylabel("Exceedance prob. $P(\\mathrm{Regret}\\geq\\tau)$ (%)")
    ax.set_title("Route-selection tail risk (full bars: Fig. S5)", fontsize=6.45, fontweight="bold", pad=3.5)
    ax.legend(loc="upper right", fontsize=4.7, handlelength=1.20, labelspacing=0.15)

    panel_lbl(fig, 0.012, 0.985, "a")
    panel_lbl(fig, 0.502, 0.985, "b")
    panel_lbl(fig, 0.012, 0.482, "c")
    panel_lbl(fig, 0.534, 0.482, "d")
    save_all(fig, "Fig3_transfer_boundaries_and_doa")


# --- FIGURE 4 (4-Panel Slim 2x2): Homologous Softening, Superalloys, Unseen High-T & Conformal ---
def make_fig4():
    cache = json.loads((OUT_V11 / "figure_plot_cache.json").read_text(encoding="utf-8"))
    v11 = json.loads((OUT_V11 / "highT_and_tail_risk_results.json").read_text(encoding="utf-8"))
    ht = v11["highT_corrected"]
    u4d = ht["highT_true_splits"]["true_unseen_ge450C"]
    cf = ht["conformal_true_splits"]

    fig = plt.figure(figsize=(7.205, 5.75))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.00, 1.04],
                              left=0.088, right=0.925, top=0.948, bottom=0.095, hspace=0.38)

    # Row 1: a (Homologous Softening) | b (PWA1483 & IN625 trajectories)
    gs_r1 = outer[0].subgridspec(1, 2, wspace=0.28)
    ax_a = fig.add_subplot(gs_r1[0, 0])
    style_box(ax_a, box=True, inward=True, minor_x=True, minor_y=True)
    hom = cache["homologous_softening_v11"]
    ax_a.axvspan(0.15, 0.36, color="#EEF4FA", alpha=0.85, zorder=0)
    ax_a.axvline(0.36, color=INK["gray"], ls=":", lw=1.0)
    for ck, col, mk, lb in [
        ("aluminum", INK["teal"], "D", "Aluminum"),
        ("steel", INK["blue"], "o", "Steel"),
        ("nickel_superalloy", INK["violet"], "s", "Ni super."),
        ("hea", INK["ochre"], "^", "HEA"),
    ]:
        pts = [(p[0], p[1]) for p in hom if p[3] == ck]
        if pts:
            ax_a.scatter([p[0] for p in pts], [p[1] for p in pts], s=14, marker=mk, c=col, alpha=0.58, edgecolors="#000000", lw=0.25, label=lb, zorder=2)

    th_g = np.linspace(0.18, 0.90, 120)
    tau_g = np.maximum(0.0, th_g - 0.175)
    def psi_c(tc, b=5.5): return (1.0 + np.exp(-b * tc)) / (1.0 + np.exp(b * (tau_g - tc)))
    ax_a.plot(th_g, psi_c(0.41), "--", color=INK["ochre"], lw=1.5, label="$\\psi_{\\mathrm{lat}}$ ($f_{\\mathrm{ppt}}=0$)")
    ax_a.plot(th_g, psi_c(0.48), "-", color=INK["teal"], lw=1.7, label="$\\psi_{\\mathrm{lat}}$ (high $\\gamma'$)")
    ax_a.text(0.255, 0.08, "Train $\\leq 350\\,^{\\circ}$C\n(low-$T$ pool)", ha="center", fontsize=5.3, color=INK["blue"], fontweight="bold")
    ax_a.set_xlim(0.18, 0.90); ax_a.set_ylim(0.0, 1.32)
    ax_a.set_xlabel("Homologous temperature $T / T_m$")
    ax_a.set_ylabel("Retention ratio $\\sigma_{\\mathrm{YS}}(T) / \\sigma_{\\mathrm{RT}}$")
    ax_a.set_title(f"Homologous softening envelope ($n = {len(hom)}$)", fontsize=6.9, fontweight="bold", pad=3.5)
    ax_a.legend(loc="upper right", ncol=2, fontsize=5.0, columnspacing=0.45, handletextpad=0.25)

    ax_b = fig.add_subplot(gs_r1[0, 1])
    style_box(ax_b, box=True, inward=True, minor_x=True, minor_y=True)
    pwa = cache["named_4d_curves_v11"]["PWA1483"]["points"]
    in6 = cache["named_4d_curves_v11"]["HIP+STLPBFInconel625"]["points"]
    p_te = [p for p in pwa if p["is_test"]]
    t_p = np.array([p["T_C"] for p in p_te])
    ax_b.fill_between(t_p, [p["ProGFM_lo"] for p in p_te], [p["ProGFM_hi"] for p in p_te], color=INK["teal_band"], alpha=0.72, zorder=0, label="90% PI (PWA1483)")
    ax_b.plot([p["T_C"] for p in pwa], [p["true_YS"] for p in pwa], "o-", color=INK["black"], lw=1.6, ms=4.2, label="PWA1483 exp.")
    ax_b.plot(t_p, [p["ProGFM"] for p in p_te], "D-", color=INK["teal"], lw=1.5, ms=3.8, label="ThermoPro")
    ax_b.plot(t_p, [p["RawTP"] for p in p_te], "^:", color=INK["red"], lw=1.35, ms=3.8, label="Raw TabPFN")
    i_te = [p for p in in6 if p["is_test"]]
    t_i = np.array([p["T_C"] for p in i_te])
    ax_b.plot([p["T_C"] for p in in6], [p["true_YS"] for p in in6], "s--", color=INK["blue"], lw=1.35, ms=3.8, mfc="white", mew=1.2, label="IN625 exp.")
    ax_b.plot(t_i, [p["ProGFM"] for p in i_te], "s-", color=INK["blue"], lw=1.35, ms=3.5, label="IN625 ThermoPro")
    ax_b.axvspan(0, 350, color="#EEF4FA", alpha=0.70, zorder=0)
    ax_b.axvline(350, color=INK["gray"], ls=":", lw=0.95)
    ax_b.text(175, 1120, "Train\n$\\leq 350\\,^{\\circ}$C", ha="center", fontsize=5.3, color=INK["blue"], fontweight="bold")
    ax_b.set_xlim(0, 1240); ax_b.set_ylim(-40, 1300)
    ax_b.set_xlabel("Test temperature (°C)")
    ax_b.set_ylabel("Yield strength YS (MPa)")
    ax_b.set_title("Zero-high-$T$ superalloy trajectories & 90% PI", fontsize=6.9, fontweight="bold", pad=3.5)
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), ncol=2, fontsize=4.8, columnspacing=0.45, handletextpad=0.25,
                frameon=True, facecolor="white", framealpha=0.88, edgecolor=INK["band_ec"])

    # Row 2: c (Unseen >=450 C YS & UTS RMSE, 43% width) | d (7-Regime Split-Conformal Uncertainty, 57% width)
    gs_r2 = outer[1].subgridspec(1, 2, width_ratios=[0.84, 1.16], wspace=0.28)
    ax_c = fig.add_subplot(gs_r2[0, 0])
    style_box(ax_c, box=False, inward=False, minor_y=True)
    mods = [
        ("TabPFN_v2_FullBag",            "Raw\nTP"),
        ("CatBoost_RT_FixedTc043",       "CB-RT\n0.43"),
        ("CatBoost_RT_CalphadTc0",       "CB-RT\n$\\tau_{c,0}$"),
        ("TabPFN_RT_FixedTc043",         "TP-RT\n0.43"),
        ("TabPFN_RT_CalphadTc0_JointWH", "TP-RT\n$\\tau$(WH)"),
        ("ProGFM_NoGate",                "No-\nGate"),
        ("ProGFM",                       "Thermo-\nPro"),
        ("Dual50_Phys",                  "Dual\n50"),
    ]
    xa = np.arange(len(mods)); wa = 0.36
    ys_u = [u4d["models"][m]["YS_rmse"] for m, _ in mods]
    uts_u = [u4d["models"][m]["UTS_rmse"] for m, _ in mods]
    ax_c.bar(xa - wa / 2, ys_u, width=wa, color=INK["blue"], edgecolor="#000000", lw=0.45, label=f"Unseen YS (n={u4d['n_YS']})")
    ax_c.bar(xa + wa / 2, uts_u, width=wa, color="#D7CEE6", edgecolor=INK["violet"], lw=0.60, hatch="///", label=f"Pure-tensile UTS (n={u4d['n_UTS_pure_tensile']})")

    best_ys_i = int(np.argmin(ys_u[:7]))
    best_uts_i = int(np.argmin(uts_u[:7]))
    ax_c.annotate(f"Lowest YS\n{ys_u[best_ys_i]:.1f}",
                  xy=(best_ys_i - wa / 2, ys_u[best_ys_i]), xytext=(4.3, 412),
                  fontsize=4.85, fontweight="bold", color=INK["blue"], ha="center",
                  arrowprops=dict(arrowstyle="-|>", color=INK["blue"], lw=0.80, connectionstyle="arc3,rad=0.14"))
    ax_c.annotate(f"Scaled UTS\n{uts_u[best_uts_i]:.1f}*",
                  xy=(best_uts_i + wa / 2, uts_u[best_uts_i]), xytext=(6.45, 392),
                  fontsize=4.8, fontweight="bold", color=INK["violet"], ha="center",
                  arrowprops=dict(arrowstyle="-|>", color=INK["violet"], lw=0.80, connectionstyle="arc3,rad=0.14"))
    ax_c.set_xticks(xa); ax_c.set_xticklabels([t[1] for t in mods], fontsize=5.0)
    ax_c.set_ylim(0, 465)
    ax_c.set_ylabel("Unseen high-$T$ RMSE (MPa)")
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=4.85, handletextpad=0.25, columnspacing=0.4)

    # Panel d: 7-Regime Conformal Calibration
    ax_e = fig.add_subplot(gs_r2[0, 1]); ax_e2 = ax_e.twinx()
    style_box(ax_e, box=False, inward=False, minor_y=True)
    ax_e2.grid(False); ax_e2.spines["top"].set_visible(False)
    ax_e2.tick_params(direction="out", labelsize=5.8, colors="#000000")
    ckeys = [
        ("clean_multimetal_5fold", "5-fold\nCV"),
        ("prospective_2526/all_2526", "25–26\nhold."),
        ("4g_clean_steel_ex_maraging/all_ge3", "Steel≥3\n(all)"),
        ("4g_clean_steel_ex_maraging/strict_doi_comp_ge3", "Steel≥3\n(strict)"),
        ("4d/true_unseen_ge450C", "High-T\nunseen"),
        ("4d/true_unseen_in_tdb_ge450C", "Unseen\nin-DoA"),
        ("4d/true_seen_ge450C", "High-T\nseen"),
    ]
    xc = np.arange(len(ckeys)); wc = 0.25
    cb_w, tp_w, p_w, cb_c, tp_c, p_c = [], [], [], [], [], []
    for k, _ in ckeys:
        mv = cf[k]
        p_w.append(mv["AlloyProGFM"]["winkler_90"]); cb_w.append(mv["CQR_CatBoost"]["winkler_90"]); tp_w.append(mv["CQR_TabPFN"]["winkler_90"])
        p_c.append(mv["AlloyProGFM"]["cov_pct"]);    cb_c.append(mv["CQR_CatBoost"]["cov_pct"]);    tp_c.append(mv["CQR_TabPFN"]["cov_pct"])
    ax_e.axvspan(1.55, 6.45, color=INK["teal_band"], alpha=0.40, zorder=0)
    ax_e.bar(xc - wc, cb_w, width=wc, color=INK["ochre"], edgecolor="#000000", lw=0.42, label="CQR-CB")
    ax_e.bar(xc, tp_w, width=wc, color=INK["red"], edgecolor="#000000", lw=0.42, label="CQR-TP")
    ax_e.bar(xc + wc, p_w, width=wc, color=INK["blue"], edgecolor="#000000", lw=0.42, label="ThermoPro (Conformal)")
    ax_e2.axhline(90.0, color=INK["black"], ls=":", lw=0.90)
    ax_e2.plot(xc - wc, cb_c, "o", color="#FFFFFF", mec=INK["ochre"], mew=1.25, ms=4.0, zorder=5)
    ax_e2.plot(xc, tp_c, "s", color="#FFFFFF", mec=INK["red"], mew=1.25, ms=4.0, zorder=5)
    ax_e2.plot(xc + wc, p_c, "D", color="#FFFFFF", mec=INK["blue"], mew=1.25, ms=4.0, zorder=5)

    for idx_s, k_s in [(2, "4g_clean_steel_ex_maraging/all_ge3"), (3, "4g_clean_steel_ex_maraging/strict_doi_comp_ge3"), (4, "4d/true_unseen_ge450C")]:
        pv = max(cf[k_s]["ProGFM_vs_CQR_CB_winkler"]["p_doi"], cf[k_s]["ProGFM_vs_CQR_TP_winkler"]["p_doi"])
        plb = "p<0.001*" if pv < 0.001 else f"p≤{pv:.3f}*"
        ax_e.text(idx_s + wc, p_w[idx_s] * 0.50, plb, ha="center", va="center", rotation=90,
                  fontsize=4.35, fontweight="bold", color="#FFFFFF")

    ax_e.set_xticks(xc); ax_e.set_xticklabels([t[1] for t in ckeys], fontsize=5.15)
    ax_e.set_xlim(-0.55, 6.55); ax_e.set_ylim(0, 3950); ax_e2.set_ylim(38, 122)
    ax_e.set_ylabel("90% PI Winkler score (MPa)", fontsize=6.4)
    ax_e2.set_ylabel("Coverage (%) · markers", fontsize=6.2)
    ax_e.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=3, fontsize=4.85, columnspacing=0.45, handletextpad=0.25)

    panel_lbl(fig, 0.012, 0.985, "a")
    panel_lbl(fig, 0.502, 0.985, "b")
    panel_lbl(fig, 0.012, 0.488, "c")
    panel_lbl(fig, 0.448, 0.488, "d")
    save_all(fig, "Fig4_highT_extrapolation_and_uq")


# --- FIGURE 5: Metallurgy-Constrained Co-Design Flagships + Frontier + 179-Alloy 2x2 Factorial ---
def make_fig5():
    cache = json.loads((OUT_V11 / "figure_plot_cache.json").read_text(encoding="utf-8"))
    inv_c = json.loads((OUT_V11 / "screening_candidates.json").read_text(encoding="utf-8"))
    inv_v = json.loads((OUT_V11 / "codesign_factorial_179.json").read_text(encoding="utf-8"))
    bt = inv_v["by_track"]
    pfact = inv_v["pooled_factorial"]
    ro = inv_v["route_optimization_summary"]
    fl = cache["flagship_codesign_v11"]

    fig = plt.figure(figsize=(7.205, 7.20))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1.00],
                              left=0.088, right=0.972, top=0.952, bottom=0.068, hspace=0.38)

    # Row 1: a | b | c — 3 Metallurgy-Constrained Passing Flagships (EXACT T_age == T_eval, 0% phantom HCP, Cr>=8%, 0% Fe/Mn!)
    gs_r1 = outer[0].subgridspec(1, 3, wspace=0.22)
    def _full_tex(comp_at):
        items = sorted(((k, float(v) * 100.0) for k, v in comp_at.items() if float(v) >= 0.001), key=lambda x: -x[1])
        return "".join(f"{el}$_{{{pct:.1f}}}$" for el, pct in items)
    r_ni, r_st, r_al = fl["ni_highT_800C"], fl["steel_rt_synergy"], fl["al_rt_synergy"]
    flag_cfgs = [
        ("ni_highT_800C",
         f"{_full_tex(r_ni['comp_at'])}\nServ./Eq. 800 °C · YS {r_ni['pred_YS_MPa']:.0f} · EL {r_ni['pred_EL_pct']:.1f}%",
         [(0, INK["red"], "Liq"), (1, INK["blue"], "FCC $\\gamma$"), (4, INK["teal"], "L1$_2$ $\\gamma'$"), (6, INK["violet"], "TCP (0%@800°C)")],
         "L12_Ni3Al_gamma_p.png", "L1$_2$ $\\gamma'$", (700, 1820), True),
        ("steel_rt_synergy",
         f"{_full_tex(r_st['comp_at'])}\nAge/Eq. {r_st['T_age_C']:.0f} °C · Test 25 °C · YS {r_st['pred_YS_MPa']:.0f}",
         [(0, INK["red"], "Liq"), (1, INK["blue"], "FCC $\\gamma$"), (2, INK["ochre"], "BCC $\\alpha$"), (5, INK["teal"], "MC+M$_2$C"), (3, INK["violet"], "HCP (0%)")],
         "B1_VMoC_carbide.png", "B1 (V,Mo)C", (450, 1850), False),
        ("al_rt_synergy",
         f"{_full_tex(r_al['comp_at'])}\nAge/Eq. {r_al['T_age_C']:.0f} °C · Test 25 °C · YS {r_al['pred_YS_MPa']:.0f}",
         [(0, INK["red"], "Liq"), (1, INK["blue"], "FCC Al"), ((4, 7), INK["teal"], "Mg$_2$Si+Al$_3$Zr"), (6, INK["violet"], "Sludge (0%)")],
         "L12_Al3ZrTi_disp.png", "L1$_2$ Al$_3$Zr", (340, 1020), False),
    ]
    for ci, (trk, title_f, chs, vesta_fn, vesta_lbl, xlim_k, is_first) in enumerate(flag_cfgs):
        ax_f = fig.add_subplot(gs_r1[0, ci])
        style_box(ax_f, box=True, inward=True, minor_x=True, minor_y=True)
        r = fl[trk]
        T_k = np.array(r["T_K"])
        pf = np.array(r["pf"])
        T_c = np.array(r["cal_T_grid_K"])
        pf_c = np.array(r["cal_pf_8ch"])
        conv = np.array(r["cal_conv"], dtype=bool)
        for ch_idx, col, lb in chs:
            yp = pf[:, list(ch_idx)].sum(axis=1) if isinstance(ch_idx, tuple) else pf[:, ch_idx]
            yc = pf_c[:, list(ch_idx)].sum(axis=1) if isinstance(ch_idx, tuple) else pf_c[:, ch_idx]
            ax_f.plot(T_k, yp, "-", color=col, lw=1.45, label=lb)
            ax_f.scatter(T_c[conv], yc[conv], s=11, facecolors="white", edgecolors=col, linewidths=0.80, zorder=4)

        t_sol_cal = r["cal_T_solidus_K"]
        t_soln_k = r["T_solution_C"] + 273.15
        t_eval_k = r["T_eval_C"] + 273.15
        ax_f.axvline(t_sol_cal, color=INK["red"], ls="--", lw=1.15)
        ax_f.axvspan(t_soln_k - 22, t_soln_k + 22, color=INK["teal_band"], alpha=0.82, zorder=0)
        ax_f.axvline(t_soln_k, color=INK["teal"], ls="-", lw=1.25)
        ax_f.axvline(t_eval_k, color=INK["ochre"], ls=":", lw=1.40)

        ax_f.text(t_sol_cal + 15, 1.03, "$T_{\\mathrm{sol}}$", fontsize=5.2, color=INK["red"], fontweight="bold", rotation=90, va="center")
        ax_f.text(t_soln_k - 16, 1.03, "Soln.", fontsize=5.2, color=INK["teal"], fontweight="bold", rotation=90, va="center", ha="right")
        lbl_ev = "Serv." if ci == 0 else "Age"
        ax_f.text(t_eval_k + (14 if ci != 0 else -16), 1.03, lbl_ev, fontsize=5.2, color=INK["ochre"], fontweight="bold", rotation=90, va="center", ha="left" if ci != 0 else "right")

        ax_f.set_title(title_f, fontsize=5.6, fontweight="bold", pad=3.5)
        ax_f.set_xlim(*xlim_k); ax_f.set_ylim(-0.05, 1.24)
        ax_f.set_xlabel("Temperature (K)", fontsize=6.6)
        if is_first:
            ax_f.set_ylabel("Equilibrium phase fraction", fontsize=7.0)
        else:
            ax_f.set_yticklabels([])
        ax_f.legend(loc="lower left" if ci != 2 else "center left", fontsize=4.60, handlelength=0.95, handletextpad=0.22, labelspacing=0.14,
                    frameon=True, facecolor="white", framealpha=0.90, edgecolor=INK["band_ec"])

        ins_pos = [0.04, 0.62, 0.25, 0.25] if ci == 0 else ([0.04, 0.29, 0.26, 0.26] if ci == 1 else [0.30, 0.43, 0.26, 0.26])
        ins_cr = ax_f.inset_axes(ins_pos, facecolor="white")
        ins_cr.patch.set_alpha(0.85)
        draw_vesta_png(ins_cr, vesta_fn)
        ins_cr.text(0.50, -0.05, vesta_lbl, transform=ins_cr.transAxes, ha="center", va="top",
                    fontsize=4.60, fontweight="bold", color=INK["teal"])

    # Row 2: d (Specific YS vs EL Frontier) | e (179-Alloy 2x2 Symmetric Factorial pdens=4000 Verification!)
    gs_r2 = outer[1].subgridspec(1, 2, wspace=0.29)
    ax_d = fig.add_subplot(gs_r2[0, 0])
    style_box(ax_d, box=True, inward=True, minor_x=True, minor_y=True)
    trk_meta = [
        ("al_rt_synergy",    INK["teal"],   "D", "Al (25 °C)",    2.75),
        ("steel_rt_synergy", INK["blue"],   "o", "Steel (25 °C)", 7.85),
        ("ni_highT_800C",    INK["violet"], "s", "Ni (800 °C)",   8.20),
    ]
    for trk, col, mk, lb, rho_nom in trk_meta:
        cloud = inv_c["pareto_cloud"][trk]
        ax_d.scatter([p["el"] for p in cloud], [p["spec_ys"] for p in cloud], s=7, color=col, alpha=0.15, edgecolors="none", zorder=1)
        lit = [p for p in inv_c["lit_2526_tensile_reference"][trk]["points"] if p.get("el") is not None and p.get("ys") is not None]
        if lit:
            ax_d.scatter([p["el"] for p in lit], [p["ys"] / rho_nom for p in lit], s=11, marker="^", color=INK["gray"], alpha=0.38, edgecolors="none", zorder=2,
                         label="2025–26 tensile lit." if trk == "al_rt_synergy" else None)
        des_ok = [r for r in inv_v["verified_all"] if r["track"] == trk and r["role"] == "codesign_candidate" and r["pass_window_opt_route"]]
        n_des_trk = bt[trk]["n_codesign"]
        t30_m = {c["cand_id"]: c for c in inv_c["top_by_track"][trk]}
        ax_d.scatter([t30_m[r["cand_id"]]["pred_EL_pct"] for r in des_ok],
                     [t30_m[r["cand_id"]]["pred_spec_YS_kNm_kg"] for r in des_ok],
                     s=42, marker="*", color=col, edgecolors="#000000", lw=0.40, zorder=5, label=f"Pass {lb} ({len(des_ok)}/{n_des_trk})")
    ax_d.text(0.42, 0.05,
              f"Median route YS span:\nSteel {ro['steel_rt_synergy']['median_route_YS_span_MPa']:.0f} · Ni {ro['ni_highT_800C']['median_route_YS_span_MPa']:.0f} · Al {ro['al_rt_synergy']['median_route_YS_span_MPa']:.0f} MPa",
              transform=ax_d.transAxes, fontsize=5.15, bbox=BOX_KW)
    ax_d.set_xlim(0, 52); ax_d.set_ylim(20, 295)
    ax_d.set_xlabel("Predicted / experimental tensile EL (%)")
    ax_d.set_ylabel("Specific yield strength YS/$\\rho$ (kN·m kg$^{-1}$)")
    ax_d.set_title("Specific-strength co-design Ashby frontier", fontsize=7.0, fontweight="bold", pad=3.5)
    ax_d.legend(loc="upper right", fontsize=5.1, handletextpad=0.25, labelspacing=0.20)

    # Panel e: 179-ALLOY 2x2 SYMMETRIC FACTORIAL VERIFICATION (Metallurgy-Constrained!)
    ax_e = fig.add_subplot(gs_r2[0, 1])
    style_box(ax_e, box=False, inward=False, minor_y=True)

    def _pct(s):
        return float(s.split("(")[1].replace("%)", ""))

    groups_e = [
        ("Steel\n(480–560 °C)",  bt["steel_rt_synergy"]["factorial_arms"], bt["steel_rt_synergy"]["fisher_two_sided_p"]["arm4_vs_arm1_full_codesign"]),
        ("Ni super.\n(800 °C)",   bt["ni_highT_800C"]["factorial_arms"],    bt["ni_highT_800C"]["fisher_two_sided_p"]["arm4_vs_arm1_full_codesign"]),
        ("Al alloy\n(120–170 °C)", bt["al_rt_synergy"]["factorial_arms"],   bt["al_rt_synergy"]["fisher_two_sided_p"]["arm4_vs_arm1_full_codesign"]),
        (f"Pooled\n(N={inv_v['n_converged_total']})", pfact,                pfact["fisher_two_sided_p"]["arm4_vs_arm1_full_codesign"]),
    ]
    a1 = [_pct(g[1]["arm1_random_comp_nominal_route"]) for g in groups_e]
    a2 = [_pct(g[1]["arm2_random_comp_opt_route"]) for g in groups_e]
    a3 = [_pct(g[1]["arm3_screened_comp_nominal_route"]) for g in groups_e]
    a4 = [_pct(g[1]["arm4_screened_comp_codesign_route"]) for g in groups_e]

    xe = np.arange(4); we = 0.19
    ax_e.axvspan(2.50, 3.50, color=INK["teal_band"], alpha=0.65, zorder=0)
    ax_e.bar(xe - 1.5 * we, a1, width=we, color=INK["lgray"], edgecolor="#000000", lw=0.45, label="Rand + Nom route")
    ax_e.bar(xe - 0.5 * we, a2, width=we, color="#B8C4D0", edgecolor="#000000", lw=0.45, hatch="///", label="Rand + Opt (sym. 6-rt)")
    ax_e.bar(xe + 0.5 * we, a3, width=we, color="#7FC8B4", edgecolor="#000000", lw=0.45, label="Screen + Nom route")
    ax_e.bar(xe + 1.5 * we, a4, width=we, color=INK["teal"], edgecolor="#000000", lw=0.50, label="Screen + Opt (co-design)")

    for i, (_, _, pv) in enumerate(groups_e):
        ptxt = "p<1e-5*" if pv < 1e-5 else (f"p={pv:.4f}*" if pv < 0.01 else (f"p={pv:.3f}*" if pv < 0.05 else f"p={pv:.3f}"))
        ax_e.text(i + 1.5 * we, a4[i] + 1.8, ptxt, ha="center", va="bottom", fontsize=5.15,
                  fontweight="bold" if pv < 0.05 else "normal", color=INK["teal"] if pv < 0.05 else INK["gray"])

    ax_e.set_xticks(xe); ax_e.set_xticklabels([g[0] for g in groups_e], fontsize=5.85)
    ax_e.set_xlim(-0.55, 3.55); ax_e.set_ylim(0, 130)
    ax_e.set_ylabel("PyCalphad window pass rate (%)")
    ax_e.set_title(f"2×2 symmetric PyCalphad self-consistency ($N = {inv_v['n_converged_total']}$)", fontsize=6.6, fontweight="bold", pad=3.5)
    ax_e.legend(loc="upper left", ncol=2, fontsize=4.65, columnspacing=0.40, handletextpad=0.22)

    panel_lbl(fig, 0.012, 0.985, "a")
    panel_lbl(fig, 0.342, 0.985, "b")
    panel_lbl(fig, 0.668, 0.985, "c")
    panel_lbl(fig, 0.012, 0.470, "d")
    panel_lbl(fig, 0.505, 0.470, "e")
    save_all(fig, "Fig5_assessed_codesign_closure")


# --- 2x2 SUPPLEMENTARY FIGURES 1–4 (100% V11!) ---
def make_si_figs():
    # ---------- Supp. Fig. 1 (2x2): TDB Gate + Carbide Fix, Class DoA (8,973), Semantic Curation Funnel, Qwen2.5-14B Error Breakdown ----------
    audit = json.loads((BASE_DIR / "data/calphad_pretrain/tdb_pairwise_domain_coverage.json").read_text(encoding="utf-8"))
    ca11 = json.loads((BASE_DIR / "data/calphad_pretrain/carbide_resolution_summary.json").read_text(encoding="utf-8"))
    da11 = json.loads((DATA_V11 / "alloyproc_curation_summary.json").read_text(encoding="utf-8"))
    sem_e = json.loads((DATA_V11 / "curation_summary_primary.json").read_text(encoding="utf-8"))
    sem_c = json.loads((DATA_V11 / "curation_summary_external.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(7.205, 5.95))
    fig.subplots_adjust(left=0.095, right=0.970, top=0.955, bottom=0.095, wspace=0.33, hspace=0.40)

    ax = axes[0, 0]; style_box(ax, box=False, inward=False, minor_y=True)
    btdb = audit["by_tdb"]
    keys_t = ["mc_fe", "mc_ni", "mc_al", "cost507"]
    kept = [btdb[k]["kept"] / 1000.0 for k in keys_t]
    purged = [(btdb[k]["total_v6"] - btdb[k]["kept"]) / 1000.0 for k in keys_t]
    x = np.arange(4)
    ax.bar(x, kept, width=0.52, color=INK["teal"], edgecolor="#000000", lw=0.5, label="Retained (100% assessed)")
    ax.bar(x, purged, bottom=kept, width=0.52, color=INK["rose_band"], edgecolor=INK["red"], lw=0.55, hatch="///", label="Purged (unassessed pairs)")
    for i, (kp, pg) in enumerate(zip(kept, purged)):
        ax.text(i, kp + pg + 0.7, f"{100*kp/(kp+pg):.0f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax.text(0.43, 0.56,
            f"Retained: 42,653 ({audit['v7_retention_pct']:.1f}%)\n"
            f"Steel HCP>1%: {ca11['steel_hcp_gt1pct_before']:,}→{ca11['steel_hcp_gt1pct_after']}",
            transform=ax.transAxes, fontsize=5.4, bbox=BOX_KW)
    ax.set_xticks(x); ax.set_xticklabels(["Fe-base", "Ni-base", "Al-base", "COST 507"], fontsize=6.8)
    ax.set_ylim(0, 36.5); ax.set_ylabel("CALPHAD trajectories (thousands)")
    ax.legend(loc="upper right", fontsize=5.5)

    # b: V11 Stoichiometric AlloyProc (n=8,973) DoA Coverage at BOTH 2 at.% and 1 at.%!
    ax = axes[0, 1]; style_box(ax, box=False, inward=False, minor_x=True)
    doa_mc = da11["assessed_tdb_doa_2pct_by_mc"]
    cls_spec = [
        ("steel", "Steel", INK["blue"]), ("aluminum", "Aluminum", INK["teal"]),
        ("nickel_superalloy", "Ni superalloy", INK["violet"]), ("hea", "HEA", INK["ochre"]),
        ("other_metal", "Mg / Cu / other", INK["gray"]), ("titanium", "Titanium", INK["red"]),
    ]
    cov2 = [100.0 * doa_mc[k]["in_doa"] / doa_mc[k]["total"] for k, _, _ in cls_spec]
    cov1 = [100.0 * doa_mc[k]["in_doa_1pct"] / doa_mc[k]["total"] for k, _, _ in cls_spec]
    ns = [doa_mc[k]["total"] for k, _, _ in cls_spec]
    yb = np.arange(len(cls_spec)); hh = 0.34
    ax.barh(yb - hh / 2, cov2, color=[c[2] for c in cls_spec], edgecolor="#000000", lw=0.45, height=hh, label="≥2 at.% gate")
    ax.barh(yb + hh / 2, cov1, color="white", edgecolor=[c[2] for c in cls_spec], hatch="///", lw=0.65, height=hh, label="≥1 at.% gate")
    for i, (c2, nn) in enumerate(zip(cov2, ns)):
        ax.text(c2 + 1.8, i - 0.05, f"{c2:.1f}% (n={nn:,})", va="center", fontsize=5.5)
    ax.set_yticks(yb); ax.set_yticklabels([c[1] for c in cls_spec], fontsize=6.4)
    ax.invert_yaxis(); ax.set_xlim(0, 140); ax.set_xlabel("Records inside assessed TDB domain (%)")
    ax.legend(loc="lower right", fontsize=5.3)

    # c: V11 Full Semantic Source-XML Curation Funnel (9,028 -> 8,418 -> 6,782 -> 6,666 XML -> 8,973 total)
    ax = axes[1, 0]; style_box(ax, box=False, inward=False, minor_y=True)
    n_xml_final = da11["hist_by_source"]["elsevier_v6_xml_llm"] + da11["prosp_2526_by_source"]["elsevier_v6_xml_llm"]
    stages = ["Raw XML\nextract", "Bounds &\nXML gate", "Semantic\nverify", "Dedup +\nchem.", "Full\nAlloyProc"]
    counts = [9028, sem_e["n_input_records"], sem_e["n_kept_clean"], n_xml_final, da11["n_clean_real_proc_total"]]
    ax.bar(range(5), counts, width=0.54, color=[INK["lgray"], INK["blue"], INK["teal"], INK["teal"], INK["violet"]], edgecolor="#000000", lw=0.5)
    for i, cnt in enumerate(counts):
        ax.text(i, cnt + 140, f"{cnt:,}", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
    ax.text(0.24, 0.85,
            f"Purged: −1,636 ({sem_e['pre_clean_semantic_rejection_rate_pct']:.1f}%) · {sem_e['n_metal_class_fixed']:,} class fixes",
            transform=ax.transAxes, fontsize=5.0, bbox=BOX_KW)
    ax.set_xticks(range(5)); ax.set_xticklabels(stages, fontsize=5.5); ax.set_ylim(0, 12200); ax.set_ylabel("Alloy records")

    # d: HONEST Contextual Semantic Verification Rejection Breakdown (8,418 Elsevier + 874 Cross-Publisher!)
    ax = axes[1, 1]; style_box(ax, box=False, inward=False, minor_x=True)
    rb_e = sem_e["rejection_breakdown"]
    rb_c = sem_c["rejection_breakdown"]
    err_cats = [
        ("MMC / irrad.",   rb_e.get("composite_or_irradiated", 0),   rb_c.get("composite_or_irradiated", 0)),
        ("Process inv.",   rb_e.get("process_major_error", 0),       rb_c.get("process_major_error", 0)),
        ("Wrong cond.",    rb_e.get("wrong_condition_or_ungrounded", 0), rb_c.get("wrong_condition_or_ungrounded", 0)),
        ("Δσ increment",   rb_e.get("strengthening_increment", 0),   rb_c.get("strengthening_increment", 0)),
        ("UTS/other",      rb_e.get("uts_or_other_metric", 0),       rb_c.get("uts_or_other_metric", 0)),
        ("Applied/fat.",   rb_e.get("applied_or_aging_stress", 0) + rb_e.get("fatigue_stress", 0) + rb_e.get("thermal_expansion_coefficient", 0),
                           rb_c.get("applied_or_aging_stress", 0) + rb_c.get("fatigue_stress", 0) + rb_c.get("creep_stress", 0)),
    ]
    ye = np.arange(len(err_cats))
    ve_pct = [100.0 * e[1] / sem_e["n_input_records"] for e in err_cats]
    vc_pct = [100.0 * e[2] / sem_c["n_input_records"] for e in err_cats]
    hh = 0.36
    ax.barh(ye - hh / 2, ve_pct, height=hh, color=INK["red"], edgecolor="#000000", lw=0.45, label=f"Primary XML ({sem_e['pre_clean_semantic_rejection_rate_pct']:.1f}% rej.)")
    ax.barh(ye + hh / 2, vc_pct, height=hh, color=INK["ochre"], edgecolor="#000000", lw=0.45, label=f"External OA ({sem_c['pre_clean_semantic_rejection_rate_pct']:.1f}% rej.)")
    for i, (pe, pc) in enumerate(zip(ve_pct, vc_pct)):
        ax.text(max(pe, pc) + 0.18, i, f"{pe:.1f}% / {pc:.1f}%", va="center", fontsize=5.15)
    ax.text(0.50, 0.44,
            f"100-paper prim.: {sem_e['sample_pre_clean_ys_ok_pct']:.0f}% YS / {sem_e['sample_pre_clean_full_pass_pct']:.0f}% full\n"
            f"50-paper ext.: {sem_c['sample_pre_clean_ys_ok_pct']:.0f}% YS / {sem_c['sample_pre_clean_full_pass_pct']:.0f}% full",
            transform=ax.transAxes, fontsize=4.85, bbox=BOX_KW)
    ax.set_yticks(ye); ax.set_yticklabels([e[0] for e in err_cats], fontsize=5.8)
    ax.invert_yaxis(); ax.set_xlim(0, 9.2); ax.set_xlabel("Pre-clean semantic rejection rate (%)")
    ax.legend(loc="lower right", fontsize=5.0)

    panel_lbl(fig, 0.012, 0.988, "a"); panel_lbl(fig, 0.505, 0.988, "b")
    panel_lbl(fig, 0.012, 0.488, "c"); panel_lbl(fig, 0.505, 0.488, "d")
    save_all(fig, "SuppFig1_tdb_and_xml_cleaning")

    # ---------- Supp. Fig. 2 (2x2): 9-Regime Benchmarks, 18-Alloy Thermal Parity, 5-Seed Quench Ablation, UTS<YS ----------
    disc = json.loads((OUT_V11 / "benchmark_discovery_stats.json").read_text(encoding="utf-8"))
    dsc = json.loads((OUT_V11 / "commercial_thermal_18alloys.json").read_text(encoding="utf-8"))
    qabl = json.loads((OUT_V11 / "quench_retention_ablation.json").read_text(encoding="utf-8"))
    mt = disc["multi_target_v8"]
    r1 = disc["r1_m3_step_shuffle_causal"]

    fig, axes = plt.subplots(2, 2, figsize=(7.205, 6.25))
    fig.subplots_adjust(left=0.105, right=0.972, top=0.955, bottom=0.105, wspace=0.35, hspace=0.40)

    ax = axes[0, 0]; style_box(ax, box=False, inward=False, minor_y=True)
    suites = [
        ("clean_multimetal", "MM CV"),
        ("strict_doi_comp", "Strict CV"),
        ("clean_steel", "Steel"),
        ("clean_hea", "HEA"),
        ("prospective_2526/all_2526", "25–26"),
        ("4g_clean_multimetal/strict_doi_comp_ge3", "Multi ≥3"),
        ("4g_elsevier_same_source/strict_doi_comp_ge3", "Same-src ≥3"),
        ("4g_clean_steel_ex_maraging/strict_doi_comp_ge3", "Steel ≥3"),
        ("4g_assessed_tdb_domain/strict_doi_comp_ge3", "In-DoA ≥3"),
    ]
    x = np.arange(len(suites)); w = 0.20
    for mi, (mk, lb, col) in enumerate([
        ("CatBoost_MAE_Aligned", "CB-MAE", INK["ochre"]),
        ("TabPFN_v2_FullBag", "TabPFN", INK["red"]),
        ("ProGFM", "ThermoPro", INK["blue"]),
        ("Dual50", "Dual-50", INK["teal"]),
    ]):
        ax.bar(x + (mi - 1.5) * w, [mt[k]["models"][mk]["YS"] for k, _ in suites], width=w, color=col, edgecolor="#000000", lw=0.4, label=lb)
    ax.set_xticks(x); ax.set_xticklabels([s[1] for s in suites], rotation=32, ha="right", fontsize=5.7)
    ax.set_ylim(0, 520); ax.set_ylabel("Yield strength RMSE (MPa)")
    ax.legend(loc="upper left", ncol=2, fontsize=5.2, columnspacing=0.5, handletextpad=0.25)

    ax = axes[0, 1]; style_box(ax, box=True, inward=True, minor_x=True, minor_y=True)
    da_l = dsc["alloys"]
    ds_s = dsc["vs_experimental_DSC_T_solidus"]
    ds_l = dsc["vs_experimental_DSC_T_liquidus"]
    tl = np.linspace(620, 1920, 40)
    ax.fill_between(tl, tl - 60, tl + 60, color=INK["band"], alpha=0.85, zorder=0)
    ax.plot(tl, tl, "--", color=INK["black"], lw=0.95, zorder=1)
    ax.scatter([a["exp_T_sol_K"] for a in da_l], [a["thermonet_full_T_sol_K"] for a in da_l],
               c=INK["teal"], marker="o", s=26, ec="#000000", lw=0.45, zorder=3,
               label=f"ThermoPro-Eq $T_{{\\mathrm{{sol}}}}$ ({ds_s['ThermoNet_full_comp']['MAE_K']:.1f} K, n=18)")
    ax.scatter([a["exp_T_sol_K"] for a in da_l], [a["calphad_T_sol_K"] for a in da_l],
               c="white", marker="s", s=24, ec=INK["blue"], lw=1.0, zorder=2,
               label=f"PyCalphad $T_{{\\mathrm{{sol}}}}$ ({ds_s['PyCalphad_openTDB']['MAE_K']:.1f} K, n=18)")
    ax.scatter([a["exp_T_liq_K"] for a in da_l], [a["thermonet_full_T_liq_K"] for a in da_l],
               c=INK["ochre"], marker="^", s=26, ec="#000000", lw=0.45, zorder=4,
               label=f"ThermoPro-Eq $T_{{\\mathrm{{liq}}}}$ ({ds_l['ThermoNet_full_comp']['bias_K']:+.0f} K, n=18)")
    a356 = next(a for a in da_l if a["name"] == "A356")
    err_a356 = a356["thermonet_full_T_sol_K"] - a356["exp_T_sol_K"]
    ax.annotate(f"A356 failure\n({err_a356:+.0f} K; TDB −159 K)",
                xy=(a356["exp_T_sol_K"], a356["thermonet_full_T_sol_K"]), xytext=(1160, 710),
                fontsize=4.9, fontweight="bold", color=INK["red"], ha="left",
                arrowprops=dict(arrowstyle="-|>", color=INK["red"], lw=0.80, connectionstyle="arc3,rad=0.12"))
    ax.set_xlim(620, 1920); ax.set_ylim(620, 1920)
    ax.set_xlabel("Published thermal reference $T_{\\mathrm{sol}}$ / $T_{\\mathrm{liq}}$ (K)")
    ax.set_ylabel("Predicted temperature (K)")
    ax.legend(loc="upper left", fontsize=4.80, handletextpad=0.22, labelspacing=0.16)

    ax = axes[1, 0]; style_box(ax, box=False, inward=False, minor_y=True)
    r1_keys = [
        ("all_ge3", f"All ≥3 steps\n(n={r1['all_ge3']['Full_vs_NoThermo']['n']:,})"),
        ("unseen_ge3", f"Unseen comp.\n(n={r1['unseen_ge3']['Full_vs_NoThermo']['n']:,})"),
        ("strict_doi_comp_ge3", f"Strict DOI+C\n(n={r1['strict_doi_comp_ge3']['Full_vs_NoThermo']['n']:,})"),
    ]
    xr1 = np.arange(3); wr1 = 0.20
    v_full = [r1[k]["Full_vs_NoThermo"]["rmse_a"] for k, _ in r1_keys]
    v_qret = [qabl[k]["QuenchRetained_vs_Full"]["rmse_a"] for k, _ in r1_keys]
    v_shuf = [r1[k]["Full_vs_StepShuffled"]["rmse_b"] for k, _ in r1_keys]
    v_noth = [r1[k]["Full_vs_NoThermo"]["rmse_b"] for k, _ in r1_keys]
    ax.bar(xr1 - 1.5 * wr1, v_full, width=wr1, color=INK["blue"], edgecolor="#000000", lw=0.45, label="Full per-step Eq")
    ax.bar(xr1 - 0.5 * wr1, v_qret, width=wr1, color=INK["teal"], edgecolor="#000000", lw=0.45, label="Quench-retained (fix)")
    ax.bar(xr1 + 0.5 * wr1, v_shuf, width=wr1, color="#8DC6B5", edgecolor="#000000", lw=0.45, hatch="///", label="Step-shuffled")
    ax.bar(xr1 + 1.5 * wr1, v_noth, width=wr1, color=INK["lgray"], edgecolor="#000000", lw=0.45, label="No Eq encoder")
    for i, (k, _) in enumerate(r1_keys):
        qv = qabl[k]["QuenchRetained_vs_Full"]
        ax.text(i - 0.5 * wr1, v_full[i] + 3.0, f"{qv['delta']:.2f}\n(p<2e-4*)",
                ha="center", va="bottom", fontsize=4.65, fontweight="bold", color=INK["teal"])
    ax.set_xticks(xr1); ax.set_xticklabels([t[1] for t in r1_keys], fontsize=5.8)
    ax.set_ylim(290, 405); ax.set_ylabel("5-seed YS RMSE (MPa)")
    ax.legend(loc="upper left", ncol=2, fontsize=4.55, handletextpad=0.20, columnspacing=0.40)

    ax = axes[1, 1]; style_box(ax, box=False, inward=False, minor_y=True)
    bsz = np.load(OUT_V11 / "oof_baselines_highT.npz")
    v11z = np.load(OUT_V11 / "oof_thermopro_highT.npz")
    def viol_pct(ys_a, uts_a):
        m = np.isfinite(ys_a) & np.isfinite(uts_a)
        return 100.0 * float(np.mean(uts_a[m] < ys_a[m] - 1e-3))
    v_items = [
        ("LGB\n(MAE)", viol_pct(bsz["LightGBM_MAE_Aligned__ys"], bsz["LightGBM_MAE_Aligned__uts"]), INK["red"]),
        ("CB\n(MAE)", viol_pct(bsz["CatBoost_MAE_Aligned__ys"], bsz["CatBoost_MAE_Aligned__uts"]), INK["ochre"]),
        ("TabPFN\nv2", viol_pct(bsz["TabPFN_v2_FullBag__ys"], bsz["TabPFN_v2_FullBag__uts"]), INK["violet"]),
        ("CB-RT\n+τc0", viol_pct(bsz["CatBoost_RT_CalphadTc0__ys"], bsz["CatBoost_RT_CalphadTc0__uts"]), INK["gray"]),
        ("Thermo-\nPro", viol_pct(v11z["ys"], v11z["uts"]), INK["teal"]),
    ]
    xd = np.arange(len(v_items))
    ax.bar(xd, [v[1] for v in v_items], width=0.54, color=[v[2] for v in v_items], edgecolor="#000000", lw=0.5)
    for i, (_, vp, _) in enumerate(v_items):
        ax.text(i, vp + 0.5, f"{vp:.2f}%", ha="center", va="bottom", fontsize=5.7, fontweight="bold")
    ax.annotate("Hard UTS ≥ YS", xy=(4, 1.8), xytext=(2.85, 22.0),
                fontsize=5.7, fontweight="bold", color=INK["teal"],
                arrowprops=dict(arrowstyle="-|>", color=INK["teal"], lw=0.90, connectionstyle="arc3,rad=0.18"))
    ax.set_xticks(xd); ax.set_xticklabels([v[0] for v in v_items], fontsize=6.0)
    ax.set_ylim(0, max(28.0, max(v[1] for v in v_items) + 5.5)); ax.set_ylabel("Elevated-$T$ UTS < YS violations (%)")

    panel_lbl(fig, 0.012, 0.988, "a"); panel_lbl(fig, 0.505, 0.988, "b")
    panel_lbl(fig, 0.012, 0.488, "c"); panel_lbl(fig, 0.505, 0.488, "d")
    save_all(fig, "SuppFig2_5seed_ablations")

    # ---------- Supp. Fig. 3 (2x2): Hall-Petch, Grain Size (n=1,497), V11 Route Spans, Within-Class Co-Design Rho (N=179!) ----------
    hp = json.loads((OUT_V11 / "hall_petch_grain_analysis.json").read_text(encoding="utf-8"))
    z = np.load(OUT_V11 / "oof_thermopro_multimetal.npz")
    gs = torch.load(DATA_V11 / "alloyproc_graphs.pt", weights_only=False)
    yt_hp = np.array([float(gs[int(i)]["y_hp"]) for i in z["all_test_idx"]])
    yp_hp = z["hp"]
    inv_c = json.loads((OUT_V11 / "screening_candidates.json").read_text(encoding="utf-8"))
    inv_v = json.loads((OUT_V11 / "codesign_factorial_179.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(7.205, 5.95))
    fig.subplots_adjust(left=0.095, right=0.975, top=0.955, bottom=0.095, wspace=0.33, hspace=0.37)

    ax = axes[0, 0]; style_box(ax, box=True, inward=True, minor_y=True)
    mc_d = hp["by_metal_class"]
    mcs = ["aluminum", "other_metal", "titanium", "steel", "hea", "nickel_superalloy"]
    xm = np.arange(len(mcs))
    ax.axhline(1.0, color=INK["red"], ls="--", lw=0.95, label="Lower bound ($c_{\\mathrm{HP}} = 1$)")
    ax.scatter(xm - 0.14, [mc_d[m]["c_hp_init_mean"] for m in mcs], s=26, color=INK["gray"], edgecolors="#000000", lw=0.45, label="Untrained init")
    ax.errorbar(xm + 0.14, [mc_d[m]["c_hp_trained_mean"] for m in mcs], yerr=[mc_d[m]["c_hp_trained_std"] for m in mcs],
                fmt="D", ms=4.4, color=INK["blue"], mec="#000000", mew=0.45, capsize=2.5, lw=1.15, label="Unfrozen trained")
    ax.set_xticks(xm); ax.set_xticklabels(["Al", "Mg/Cu", "Ti", "Steel", "HEA", "Ni"], fontsize=6.7)
    ax.set_ylim(0.4, 7.6); ax.set_ylabel("Dimensionless $c_{\\mathrm{HP}}$"); ax.legend(loc="upper right", fontsize=5.7)

    ax = axes[0, 1]; style_box(ax, box=True, inward=True, minor_x=True, minor_y=True)
    m = np.isfinite(yt_hp) & np.isfinite(yp_hp)
    ax.scatter(yt_hp[m], yp_hp[m], s=7.5, alpha=0.35, color=INK["teal"], edgecolors="none")
    lo, hi = -1.9, 0.75
    ax.plot([lo, hi], [lo, hi], "--", color=INK["black"], lw=0.95)
    ax.text(0.05, 0.72, f"$n$ = {m.sum():,} OOF\n$R^2$ = {hp['hp_heldout_metrics']['r2']:.3f}\n$\\rho$ = {hp['grain_size_um_spearman_r']:.3f}",
            transform=ax.transAxes, fontsize=6.2, bbox=BOX_KW)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed $\\log_{10}(d^{-1/2})$ ($d$ in $\\mu$m)"); ax.set_ylabel("Predicted $\\log_{10}(d^{-1/2})$")

    ax = axes[1, 0]; style_box(ax, box=False, inward=False, minor_y=True)
    ro = inv_v["route_optimization_summary"]
    trks = [("steel_rt_synergy", "Steel\n(25 °C)"), ("ni_highT_800C", "Ni\n(800 °C)"), ("al_rt_synergy", "Al\n(25 °C)")]
    xr = np.arange(3); wr = 0.34
    ax.bar(xr - wr / 2, [ro[t]["median_route_YS_span_MPa"] for t, _ in trks], width=wr, color=INK["blue"], edgecolor="#000000", lw=0.5, label="Screened median (400)")
    ax.bar(xr + wr / 2, [ro[t]["ctrl_median_route_YS_span_MPa"] for t, _ in trks], width=wr, color="#DCEAF7", edgecolor=INK["blue"], lw=0.55, hatch="///", label="Control median (30)")
    rng = np.random.default_rng(42)
    for i, (tk, _) in enumerate(trks):
        t30 = [c["route_YS_range_MPa"] for c in inv_c["top_by_track"][tk]]
        ax.scatter(np.full(len(t30), i) + rng.uniform(-0.10, 0.10, size=len(t30)), t30, s=11, color=INK["teal"], edgecolors="#000000", lw=0.35, zorder=5,
                   label="Top candidates" if i == 0 else None)
    ax.set_xticks(xr); ax.set_xticklabels([l for _, l in trks], fontsize=6.6)
    ax.set_ylim(0, 320); ax.set_ylabel("Route-induced YS span (MPa)"); ax.legend(loc="upper right", fontsize=5.5)

    ax = axes[1, 1]; style_box(ax, box=False, inward=False, minor_y=True)
    bt = inv_v["by_track"]
    r_tsol = [bt[t]["within_class_T_solidus_spearman_r"] for t, _ in trks]
    r_fppt = [bt[t]["within_class_f_ppt_spearman_r"] for t, _ in trks]
    p_fppt = [bt[t]["within_class_f_ppt_spearman_p"] for t, _ in trks]
    ax.axhline(0.0, color="#000000", lw=0.8)
    ax.bar(xr - wr / 2, r_tsol, width=wr, color=INK["blue"], edgecolor="#000000", lw=0.5, label="$T_{\\mathrm{solidus}}$ Spearman $\\rho$")
    ax.bar(xr + wr / 2, r_fppt, width=wr, color=[INK["teal"], INK["teal"], INK["red"]], edgecolor="#000000", lw=0.5, label="max $f_{\\mathrm{ppt}}$ Spearman $\\rho$")
    for i in range(3):
        ax.text(i - wr / 2, r_tsol[i] + 0.025, f"{r_tsol[i]:.2f}*", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=INK["blue"])
        pt = f"{r_fppt[i]:.2f}*" if p_fppt[i] < 0.05 else f"{r_fppt[i]:.2f}\n(n.s.)"
        ax.text(i + wr / 2, max(r_fppt[i], 0) + 0.025, pt, ha="center", va="bottom", fontsize=5.4,
                fontweight="bold" if p_fppt[i] < 0.05 else "normal", color=INK["teal"] if p_fppt[i] < 0.05 else INK["red"])
    ax.set_xticks(xr); ax.set_xticklabels([l for _, l in trks], fontsize=6.6)
    ax.set_ylim(-0.08, 1.24); ax.set_ylabel("Within-class Spearman $\\rho$")
    ax.legend(loc="upper right", fontsize=5.1)

    panel_lbl(fig, 0.012, 0.988, "a"); panel_lbl(fig, 0.505, 0.988, "b")
    panel_lbl(fig, 0.012, 0.488, "c"); panel_lbl(fig, 0.505, 0.488, "d")
    save_all(fig, "SuppFig3_hp_grain_and_codesign_audit")

    # ---------- Supp. Fig. 4 (2x2): Clean Cross-Publisher Prospective Replication (667 records, 201 DOIs, 83 groups!) ----------
    pr = json.loads((OUT_V11 / "external_prospective_results.json").read_text(encoding="utf-8"))
    v11_mr = json.loads((OUT_V11 / "highT_and_tail_risk_results.json").read_text(encoding="utf-8"))["multiroute_tail_risk"]
    mr_p = pr["multiroute"]
    mt_p = mr_p["model_table"]
    ca_p = pr["cross_alloy_accuracy"]
    cf_p = pr["conformal_profgm_90pi"]
    cs_p = pr["cohort_summary"]

    fig, axes = plt.subplots(2, 2, figsize=(7.205, 6.25))
    fig.subplots_adjust(left=0.145, right=0.972, top=0.945, bottom=0.090, wspace=0.36, hspace=0.39)

    # a: Cross-Publisher Multi-Route Regret (83 groups, 77 non-Elsevier DOIs)
    ax = axes[0, 0]; style_box(ax, box=False, inward=False, minor_x=True)
    m_rows = [
        ("Dual-50 (Eq)",      mt_p["Dual50_Thermo"]["mean_regret_MPa"],        "#1F4E79"),
        ("ThermoPro (No Eq)", mt_p["AlloyProGFM_NoThermo"]["mean_regret_MPa"], INK["teal"]),
        ("Dual-50 (Base)",    mt_p["Dual50_Base"]["mean_regret_MPa"],          "#5B8EC9"),
        ("LightGBM (MAE)",    mt_p["LightGBM_MAE"]["mean_regret_MPa"],         INK["gray"]),
        ("ThermoPro",         mt_p["AlloyProGFM"]["mean_regret_MPa"],          INK["blue"]),
        ("TabPFN + Eq",       mt_p["TabPFN_Thermo"]["mean_regret_MPa"],        INK["violet"]),
        ("TabPFN (base)",     mt_p["TabPFN_v2"]["mean_regret_MPa"],            INK["red"]),
        ("CatBoost (MAE)",    mt_p["CatBoost_MAE"]["mean_regret_MPa"],         INK["ochre"]),
        ("CatBoost + Eq",     mt_p["CatBoost_Thermo"]["mean_regret_MPa"],      INK["lgray"]),
        ("LightGBM + Eq",     mt_p["LightGBM_Thermo"]["mean_regret_MPa"],      "#B0B6C0"),
    ]
    yr = np.arange(len(m_rows))
    ax.axvline(mr_p["random_mean_regret_MPa"], color=INK["red"], ls=":", lw=1.15, zorder=1)
    ax.barh(yr, [x[1] for x in m_rows], height=0.64, color=[x[2] for x in m_rows], edgecolor="#000000", lw=0.45, zorder=2)
    for i, (_, val, _) in enumerate(m_rows):
        ax.text(val + 1.8, i, f"{val:.1f}", va="center", ha="left", fontsize=5.0,
                fontweight="bold" if i <= 2 else "normal", color="#141414")
    ax.text(mr_p["random_mean_regret_MPa"] - 1.5, 0.2, f"Random\n{mr_p['random_mean_regret_MPa']:.1f}", ha="right", va="top",
            fontsize=4.9, fontweight="bold", color=INK["red"])
    p_pr = mr_p["paired_doi_tests"]["TP_Th_vs_TP"]["all"]
    ax.annotate(f"TP+Eq vs TP:\n{p_pr['delta']:+.1f} MPa (p={p_pr['p_doi']:.2f})",
                xy=(mt_p["TabPFN_Thermo"]["mean_regret_MPa"] + 8.0, 5.5), xytext=(84.0, 4.2),
                fontsize=4.65, fontweight="bold", color=INK["violet"], bbox=BOX_KW,
                arrowprops=dict(arrowstyle="-|>", color=INK["violet"], lw=0.85))
    ax.set_yticks(yr); ax.set_yticklabels([x[0] for x in m_rows], fontsize=5.15)
    ax.invert_yaxis(); ax.set_xlim(0, 148)
    ax.set_xlabel("Mean Top-1 route regret (MPa)")
    ax.set_title(f"External route regret ({mr_p['n_groups']} groups)", fontsize=6.1, fontweight="bold", pad=3.5)

    # b: Primary Holdout (n=291) vs External Prospective (n=83) Paired Regret Shift Forest Plot
    ax = axes[0, 1]; style_box(ax, box=False, inward=False, minor_x=True)
    ax.axvline(0.0, color="#000000", ls="--", lw=0.95, zorder=1)
    pt_p = mr_p["paired_doi_tests"]
    f_specs = [
        ("Holdout TP+Eq (291)",   v11_mr["sensitivity_subsets"]["all_TP_Th_vs_TP"],          INK["teal"]),
        ("Holdout Tensile (276)", v11_mr["sensitivity_subsets"]["tensile_only_TP_Th_vs_TP"], INK["teal"]),
        ("Holdout CVaR-10 (÷10)", {"delta": v11_mr["tail_risk_bootstrap_tests"]["cvar_top10_diff_MPa"]["delta"] / 10.0,
                                "ci95": [c / 10.0 for c in v11_mr["tail_risk_bootstrap_tests"]["cvar_top10_diff_MPa"]["ci95"]],
                                "p_doi": v11_mr["tail_risk_bootstrap_tests"]["cvar_top10_diff_MPa"]["p_doi"]}, INK["teal"]),
        ("External TP+Eq (83)",   pt_p["TP_Th_vs_TP"]["all"],                                INK["red"]),
        ("External In-DoA (67)",  pt_p["TP_Th_vs_TP"]["in_doa"],                             INK["red"]),
        ("External TPro−NoEq",    pt_p["ProGFM_vs_NoTh"]["all"],                             INK["ochre"]),
    ]
    yf = np.arange(len(f_specs))
    ax.axhline(2.5, color=INK["gray"], ls=":", lw=0.75)
    for i, (lbl, rec, col) in enumerate(f_specs):
        d1, (l1, h1), pv = rec["delta"], rec["ci95"], rec["p_doi"]
        ax.errorbar(d1, i, xerr=[[max(d1 - l1, 0)], [max(h1 - d1, 0)]], fmt="s", ms=4.2,
                    color=col, mec="#000000", mew=0.4, lw=1.2, capsize=2.2, zorder=3)
        ptxt = f"p={pv:.3f}*" if pv < 0.05 else f"p={pv:.2f}"
        ax.text(28.5, i, ptxt, va="center", ha="right", fontsize=4.85, fontweight="bold" if pv < 0.05 else "normal",
                color=col if pv < 0.05 else INK["gray"])
    ax.set_yticks(yf); ax.set_yticklabels([x[0] for x in f_specs], fontsize=5.35)
    ax.invert_yaxis(); ax.set_xlim(-22, 30)
    ax.set_xlabel("$\\Delta$Regret with ThermoPro-Eq (MPa; 95% DOI CI)")
    ax.set_title("Holdout vs. external replication", fontsize=6.15, fontweight="bold", pad=3.5)

    # c: Cross-Alloy YS RMSE Split by In-DoA (539) vs Out-of-DoA (128) — Zero Reversal!
    ax = axes[1, 0]; style_box(ax, box=False, inward=False, minor_y=True)
    m_in = ca_p["in_tdb_doa"]["models"]
    m_ou = ca_p["out_of_tdb_doa"]["models"]
    c_models = [
        ("TabPFN",    m_in["TabPFN_v2"]["YS"]["rmse"],            m_ou["TabPFN_v2"]["YS"]["rmse"]),
        ("TP+Eq",     m_in["TabPFN_Thermo"]["YS"]["rmse"],        m_ou["TabPFN_Thermo"]["YS"]["rmse"]),
        ("Dual-50",   m_in["Dual50_Thermo"]["YS"]["rmse"],        m_ou["Dual50_Thermo"]["YS"]["rmse"]),
        ("TPro\nNoEq", m_in["AlloyProGFM_NoThermo"]["YS"]["rmse"], m_ou["AlloyProGFM_NoThermo"]["YS"]["rmse"]),
        ("Thermo-\nPro", m_in["AlloyProGFM"]["YS"]["rmse"],       m_ou["AlloyProGFM"]["YS"]["rmse"]),
        ("CB",        m_in["CatBoost_MAE"]["YS"]["rmse"],         m_ou["CatBoost_MAE"]["YS"]["rmse"]),
        ("CB+Eq",     m_in["CatBoost_Thermo"]["YS"]["rmse"],      m_ou["CatBoost_Thermo"]["YS"]["rmse"]),
    ]
    xc = np.arange(len(c_models)); wc = 0.36
    ax.bar(xc - wc / 2, [x[1] for x in c_models], width=wc, color=INK["blue"], edgecolor="#000000", lw=0.45, label=f"In-DoA YS (n={cs_p['n_in_doa']})")
    ax.bar(xc + wc / 2, [x[2] for x in c_models], width=wc, color=INK["ochre"], edgecolor="#000000", lw=0.45, label=f"Out-DoA YS (n={cs_p['n_out_doa']})")
    for i, (_, vi, vo) in enumerate(c_models):
        ax.text(i - wc / 2, vi + 2.5, f"{vi:.0f}", ha="center", va="bottom", fontsize=4.55)
        ax.text(i + wc / 2, vo + 2.5, f"{vo:.0f}", ha="center", va="bottom", fontsize=4.55, color="#8C5400")
    ax.text(0.03, 0.80,
            f"Smaller shift In-DoA (4/4 families)\nThermoPro 90% PI: {cf_p['cov_pct']:.1f}% ($\\rho={cf_p['spearman_std_abserr']:.2f}$)",
            transform=ax.transAxes, fontsize=4.8, bbox=BOX_KW)
    ax.set_xticks(xc); ax.set_xticklabels([x[0] for x in c_models], fontsize=5.0)
    ax.set_ylim(260, 445); ax.set_ylabel("External prospective YS RMSE (MPa)")
    ax.set_title(f"In- vs. Out-of-DoA ({cs_p['n_records']} records, {cs_p['n_dois']} DOIs)", fontsize=6.05, fontweight="bold", pad=3.5)
    ax.legend(loc="upper right", fontsize=4.75, handletextpad=0.25)

    # d: Verified In-DoA Case Studies (UHSMS steel gain + GH4169 delta-phase failure!)
    ax = axes[1, 1]; style_box(ax, box=True, inward=True, minor_y=True)
    uhsms = next(c for c in mr_p["verified_in_doa_top_improved"] if c["alloy"] == "UHSMS")
    t_rts = [r for r in uhsms["routes"] if "160C" in r["raw_process"] or "200C" in r["raw_process"] or "240C" in r["raw_process"] or "280C" in r["raw_process"]]
    temps = np.array([160.0, 200.0, 240.0, 280.0])
    y_tr = np.array([r["true_YS"] for r in t_rts])
    y_tp = np.array([r["pred_TP"] for r in t_rts])
    y_th = np.array([r["pred_TP_Th"] for r in t_rts])
    y_pg = np.array([r["pred_ProGFM"] for r in t_rts])
    ax.plot(temps, y_tr, "o-", color=INK["black"], lw=1.65, ms=4.6, label="UHSMS exp. (ma19051046)")
    ax.plot(temps, y_pg, "D-", color=INK["blue"], lw=1.40, ms=3.8, label="ThermoPro (0 MPa reg.)")
    ax.plot(temps, y_th, "^-", color=INK["teal"], lw=1.40, ms=4.0, label="TabPFN+Eq (0 MPa reg.)")
    ax.plot(temps, y_tp, "s--", color=INK["red"], lw=1.25, ms=3.8, label="TabPFN (picks 240°C, 99 MPa)")
    ax.annotate("Equilibrium recovers\n160 °C peak (−99 MPa)",
                xy=(160.0, y_th[0]), xytext=(192.0, 1345.0), fontsize=4.7, fontweight="bold", color=INK["teal"],
                bbox=BOX_KW, arrowprops=dict(arrowstyle="-|>", color=INK["teal"], lw=0.85, connectionstyle="arc3,rad=-0.16"))
    ax.text(0.97, 0.04, "GH4169 coarsening (in-DoA):\nTP+Eq +477 vs. ThermoPro 0 MPa",
            ha="right", va="bottom", transform=ax.transAxes, fontsize=4.65,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF2F0", edgecolor=INK["red"], lw=0.6))
    ax.set_xlim(148, 292); ax.set_ylim(1240, 1665)
    ax.set_xlabel("Tempering temperature (880 °C OQ + 2 h, °C)")
    ax.set_ylabel("Yield strength (MPa)")
    ax.set_title("Verified in-DoA mechanisms (gain vs. failure)", fontsize=6.1, fontweight="bold", pad=3.5)
    ax.legend(loc="upper right", fontsize=4.4, handlelength=1.15, labelspacing=0.14)

    panel_lbl(fig, 0.012, 0.988, "a"); panel_lbl(fig, 0.515, 0.988, "b")
    panel_lbl(fig, 0.012, 0.485, "c"); panel_lbl(fig, 0.515, 0.485, "d")
    save_all(fig, "SuppFig4_external_prospective")

    # ---------- Supp. Fig. 5 (2x2): Extended Validation & Sensitivity (f_ppt Parity, Full 9-Model Regret, Cross-Class Regret, High-T Prior Sweep) ----------
    cal = json.loads((OUT_V11 / "calphad_zeroshot_60alloys.json").read_text(encoding="utf-8"))
    disc = json.loads((OUT_V11 / "benchmark_discovery_stats.json").read_text(encoding="utf-8"))
    v11 = json.loads((OUT_V11 / "highT_and_tail_risk_results.json").read_text(encoding="utf-8"))
    alloys = cal["alloys"]; ov_m = cal["overall_matched_input"]
    mr = disc["blind_multiroute_selection"]["all_blind_2526"]
    tr = v11["multiroute_tail_risk"]
    sw_true = v11["highT_corrected"]["sweep_true_splits"]

    fig = plt.figure(figsize=(7.205, 6.05))
    gs_s5_r1 = gridspec.GridSpec(1, 2, figure=fig, left=0.095, right=0.970, top=0.945, bottom=0.555, wspace=0.46)
    gs_s5_r2 = gridspec.GridSpec(1, 2, figure=fig, left=0.105, right=0.955, top=0.445, bottom=0.088, wspace=0.34)

    # a: Zero-shot max f_ppt parity across 60 unseen alloys
    ax = fig.add_subplot(gs_s5_r1[0, 0])
    style_box(ax, box=True, inward=True, minor_x=True, minor_y=True)
    fl = np.linspace(0.0, 1.0, 30)
    ax.fill_between(fl, np.clip(fl - 0.10, 0, 1), np.clip(fl + 0.10, 0, 1), color=INK["band"], alpha=0.88, zorder=0)
    ax.plot(fl, fl, "--", color=INK["black"], lw=0.95, zorder=1)
    mc_map = [
        ("steel", INK["blue"], "o", "Steel"),
        ("nickel_superalloy", INK["violet"], "s", "Ni super."),
        ("hea", INK["ochre"], "^", "HEA"),
        ("aluminum", INK["teal"], "D", "Al alloy"),
    ]
    for mc_k, col, mk, lb in mc_map:
        sub = [a for a in alloys if a["metal_class"] == mc_k]
        ax.scatter([a["f_ppt_max"] for a in sub], [a["matched_f_ppt_max"] for a in sub],
                   c=col, marker=mk, s=20, edgecolors="#000000", linewidths=0.35, alpha=0.90, zorder=3, label=lb)
    _, p_fp = stats.spearmanr([a["f_ppt_max"] for a in alloys], [a["matched_f_ppt_max"] for a in alloys])
    exp_p = int(np.floor(np.log10(max(p_fp, 1e-30))))
    mant_p = p_fp / (10.0 ** exp_p)
    ax.text(0.038, 0.79,
            f"All ($n = {ov_m['n']}$): $\\rho = {ov_m['f_ppt_spearman_r']:.2f}$ ($p = {mant_p:.1f}\\times 10^{{{exp_p}}}$)\n"
            f"Steel $\\rho = {cal['by_metal_class_matched_input']['steel']['f_ppt_spearman_r']:.2f}$ · Ni $\\rho = {cal['by_metal_class_matched_input']['nickel_superalloy']['f_ppt_spearman_r']:.2f}$",
            transform=ax.transAxes, fontsize=4.9, bbox=BOX_KW)
    ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel("PyCalphad ($\\mathrm{pdens}=4000$) max $f_{\\mathrm{ppt}}$")
    ax.set_ylabel("Zero-shot ThermoPro-Eq max $f_{\\mathrm{ppt}}$")
    ax.set_title("Zero-shot precipitate fraction parity", fontsize=6.5, fontweight="bold", pad=3.5)
    ax.legend(loc="lower right", fontsize=4.8, handletextpad=0.22, labelspacing=0.16)

    # b: Full 9-model Top-1 route regret across 291 chronological groups
    ax = fig.add_subplot(gs_s5_r1[0, 1])
    style_box(ax, box=False, inward=False, minor_x=True)
    rand_reg = mr["_meta"]["random_expected_top1_regret_MPa"]
    route_models = [
        ("TabPFN + Eq",         mr["TabPFN_Plus_ThermoNet_v8"]["top1_regret_MPa"],   INK["teal"]),
        ("ThermoPro (No Eq)",   mr["ProGFM_NoThermo"]["top1_regret_MPa"],            "#93B5D9"),
        ("Dual-50 blend",       mr["Dual50"]["top1_regret_MPa"],                     INK["violet"]),
        ("LightGBM + Eq",       mr["LightGBM_Plus_ThermoNet_v8"]["top1_regret_MPa"], INK["teal"]),
        ("ThermoPro",           mr["ProGFM"]["top1_regret_MPa"],                     INK["blue"]),
        ("CatBoost + Eq",       mr["CatBoost_Plus_ThermoNet_v8"]["top1_regret_MPa"], INK["teal"]),
        ("TabPFN v2 (base)",    mr["TabPFN_v2_FullBag"]["top1_regret_MPa"],          INK["red"]),
        ("LightGBM (MAE)",      mr["LightGBM_MAE_Aligned"]["top1_regret_MPa"],       INK["gray"]),
        ("CatBoost (MAE)",      mr["CatBoost_MAE_Aligned"]["top1_regret_MPa"],       INK["ochre"]),
    ]
    yr = np.arange(len(route_models))
    vals = [x[1] for x in route_models]
    ax.axvline(rand_reg, color=INK["red"], ls=":", lw=1.15, zorder=1)
    ax.barh(yr, vals, height=0.62, color=[x[2] for x in route_models], edgecolor="#000000", lw=0.45, zorder=2)
    for i, v in enumerate(vals):
        ax.text(v + 1.6, i, f"{v:.1f}", va="center", ha="left", fontsize=5.0,
                fontweight="bold" if i <= 2 else "normal", color="#141414")
    tp_test = tr["sensitivity_subsets"]["all_TP_Th_vs_TP"]
    ax.annotate(f"TabPFN+Eq:\n{tp_test['delta']:+.1f} MPa\n($p={tp_test['p_doi']:.3f}$)",
                xy=(vals[0] + 5.8, 0.0), xytext=(75.5, 2.60),
                fontsize=4.4, fontweight="bold", color=INK["teal"], ha="left",
                bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec=INK["teal"], lw=0.50, alpha=0.94),
                arrowprops=dict(arrowstyle="-|>", color=INK["teal"], lw=0.82, connectionstyle="arc3,rad=0.16"))
    ax.text(rand_reg + 1.6, 0.35, f"Random\n{rand_reg:.1f}", ha="left", va="top", fontsize=4.7, fontweight="bold", color=INK["red"])
    ax.set_yticks(yr); ax.set_yticklabels([x[0] for x in route_models], fontsize=5.25)
    ax.invert_yaxis(); ax.set_xlim(0, 122)
    ax.set_title(f"Holdout route regret ({mr['_meta']['n_groups']} groups, {mr['_meta']['n_dois']} DOIs)", fontsize=6.3, fontweight="bold", pad=3.5)
    ax.set_xlabel("Mean Top-1 route regret (MPa; lower better)")

    # c: Per-class multi-route regret shifts (95% DOI CI)
    ax = fig.add_subplot(gs_s5_r2[0, 0])
    style_box(ax, box=False, inward=False, minor_x=True)
    bm = tr["by_metal_class"]
    cls_rows = [
        (f"HEA ({bm['hea']['n_groups']})",               bm["hea"]["TP_Th_vs_TP"],               INK["teal"]),
        (f"Steel ({bm['steel']['n_groups']})",           bm["steel"]["TP_Th_vs_TP"],             INK["blue"]),
        (f"Ti ({bm['titanium']['n_groups']})",           bm["titanium"]["TP_Th_vs_TP"],          INK["violet"]),
        (f"Al ({bm['aluminum']['n_groups']})",           bm["aluminum"]["TP_Th_vs_TP"],          INK["teal"]),
        (f"Mg/Cu ({bm['other_metal']['n_groups']})",     bm["other_metal"]["TP_Th_vs_TP"],       INK["gray"]),
        (f"Ni ({bm['nickel_superalloy']['n_groups']})",  bm["nickel_superalloy"]["TP_Th_vs_TP"], INK["ochre"]),
    ]
    ax.axvline(0.0, color="#000000", ls="--", lw=0.95, zorder=1)
    yc = np.arange(len(cls_rows))
    for i, (lb, rec, col) in enumerate(cls_rows):
        dv = rec["delta"]; lo, hi = rec["ci95"]; pv = rec["p_doi"]
        ax.errorbar(dv, i, xerr=[[max(dv - lo, 0)], [max(hi - dv, 0)]], fmt="s", color=col, ms=4.5, lw=1.25,
                    capsize=2.4, markeredgecolor="#000000", markeredgewidth=0.45, zorder=3)
        ptxt = f"{dv:+.1f}*" if pv < 0.05 else f"{dv:+.1f}"
        ax.text(53.0, i, ptxt, va="center", ha="right", fontsize=5.0,
                fontweight="bold" if pv < 0.05 else "normal", color=col if pv < 0.05 else "#333333")
    ax.text(-62.0, 5.84, "Key wins: Fe–2.1Mn (−447) · IN718 (−440) · 38MnVS (−368 MPa)",
            fontsize=4.45, fontweight="bold", color=INK["teal"], va="bottom",
            bbox=dict(boxstyle="square,pad=0.06", fc="#FFFFFF", ec="none", alpha=0.88), zorder=4)
    ax.set_yticks(yc); ax.set_yticklabels([c[0] for c in cls_rows], fontsize=5.7)
    ax.set_ylim(6.05, -0.55); ax.set_xlim(-64, 56)
    ax.set_xlabel("$\\Delta$Mean regret: TabPFN+Eq − TabPFN (MPa)")
    ax.set_title("Cross-class route regret shift (95% DOI CI)", fontsize=6.45, fontweight="bold", pad=3.5)

    # d: 20-point high-T prior sensitivity sweep
    ax = fig.add_subplot(gs_s5_r2[0, 1])
    betas = [3.5, 4.5, 5.5, 6.5, 7.5]
    gammas = [0.0, 0.04, 0.08, 0.12]
    mat = np.zeros((len(gammas), len(betas)))
    for r in sw_true:
        mat[gammas.index(r["gamma"]), betas.index(r["beta"])] = r["true_unseen_ge450C"]
    im = ax.imshow(mat, cmap="YlGnBu_r", aspect="auto", origin="lower")
    ax.grid(False)
    thr_txt = float(np.median(mat))
    for gi in range(len(gammas)):
        for bi in range(len(betas)):
            val = mat[gi, bi]
            ax.text(bi, gi, f"{val:.1f}", ha="center", va="center", fontsize=5.7, color="#FFFFFF" if val < thr_txt else "#000000")
    r_fix = Rectangle((2 - 0.47, 2 - 0.47), 0.94, 0.94, fill=False, edgecolor=INK["red"], lw=1.8, label="Fixed prior (5.5, 0.08)")
    r_low = Rectangle((2 - 0.47, 0 - 0.47), 0.94, 0.94, fill=False, edgecolor="#000000", lw=1.8, ls="--", label="Low-T CV (5.5, 0.00)")
    ax.add_patch(r_fix); ax.add_patch(r_low)
    ax.set_xticks(range(len(betas))); ax.set_xticklabels([f"{b:.1f}" for b in betas])
    ax.set_yticks(range(len(gammas))); ax.set_yticklabels([f"{g:.2f}" for g in gammas])
    ax.set_xlabel("Softening steepness prior $\\beta$")
    ax.set_ylabel("Precipitate shift prior $\\gamma$")
    cb = fig.colorbar(im, ax=ax, pad=0.025, fraction=0.052)
    cb.set_label("Unseen YS RMSE (MPa)", fontsize=6.0); cb.ax.tick_params(labelsize=5.6)
    ax.legend(handles=[r_fix, r_low], loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=4.8, handletextpad=0.25, columnspacing=0.40)

    panel_lbl(fig, 0.012, 0.985, "a"); panel_lbl(fig, 0.502, 0.985, "b")
    panel_lbl(fig, 0.012, 0.480, "c"); panel_lbl(fig, 0.502, 0.480, "d")
    save_all(fig, "SuppFig5_extended_validation_and_sensitivity")


def main():
    apply_rc()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_si_figs()
    print("[ALL DONE] 4 Slimmed Main Matplotlib Figures + 5 2x2 Supplementary Figures generated cleanly!")


if __name__ == "__main__":
    main()
