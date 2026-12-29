#!/usr/bin/env python3
"""Solidus and liquidus evaluation of ThermoPro-Eq across 18 commercial reference alloys."""

import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / ".pydeps"))
sys.path.insert(0, str(BASE_DIR / ".pydeps_v4"))
sys.path.insert(0, str(BASE_DIR / "src"))

from build_dataset import build_element_graph_and_globals, load_physics_tables
from build_dataset_v4 import compute_extra_global_physics
from thermopro.models import ThermoNet_v6
from thermopro.phase_channels import verify_channel_mapping
from run_v8_external_dsc_benchmark import EXTERNAL_DSC_ALLOYS, _run_pycalphad_dsc


def main():
    verify_channel_mapping()
    device = "cuda:2" if torch.cuda.is_available() else "cpu"
    meta = json.loads((BASE_DIR / "data/alloyproc/feature_metadata_v8.json").read_text(encoding="utf-8"))
    miedema_pair, el_props = load_physics_tables(BASE_DIR / "data/raw")
    tn = ThermoNet_v6(
        comp_node_dim=meta["comp_node_dim"], comp_edge_dim=meta["comp_edge_dim"],
        global_comp_dim=meta["global_comp_dim"], d_model=224, n_comp_layers=4, n_thermo_layers=2, n_heads=8, dropout=0.0,
    ).to(device)
    ck = torch.load(BASE_DIR / "checkpoints/thermopro_eq_production.pt", map_location="cpu", weights_only=False)
    tn.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck, strict=True)
    tn.eval()

    # Reuse existing PyCalphad pdens=4000 solidus/liquidus if available, else compute fresh
    v8_p = BASE_DIR / "results/v8_external_experimental_dsc_benchmark.json"
    if v8_p.exists():
        results = json.loads(v8_p.read_text(encoding="utf-8"))["alloys"]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=18) as ex:
            for r in ex.map(_run_pycalphad_dsc, EXTERNAL_DSC_ALLOYS):
                if r:
                    results.append(r)

    n_solvus_viol = 0
    for r in results:
        for tag, cmap in [("full", r["comp_at"]), ("matched_tdb", {k[0].upper() + k[1:].lower(): v for k, v in r["comp_tdb_top5"].items()})]:
            _, x_i, ei_i, ea_i, gc14, _ = build_element_graph_and_globals(cmap, miedema_pair, el_props)
            ex6, _ = compute_extra_global_physics(cmap, float(gc14[8] * 3000.0), miedema_pair, el_props)
            gc20 = np.concatenate([gc14, ex6], axis=0)
            ne = x_i.shape[0]
            cx = torch.zeros((1, ne, meta["comp_node_dim"]), dtype=torch.float32, device=device)
            cea = torch.zeros((1, ne, ne, meta["comp_edge_dim"]), dtype=torch.float32, device=device)
            cm = torch.ones((1, ne), dtype=torch.bool, device=device)
            cx[0] = torch.from_numpy(x_i)
            for ek in range(ei_i.shape[1]):
                cea[0, int(ei_i[0, ek]), int(ei_i[1, ek])] = torch.from_numpy(ea_i[ek])
            gc = torch.from_numpy(gc20).unsqueeze(0).to(device)
            with torch.no_grad():
                _, z_c, _ = tn.encode_chemistry(cx, cea, cm, gc)
                cr = tn.predict_critical(z_c)[0].cpu().numpy()
            r[f"thermonet_{tag}_T_sol_K"] = round(float(cr[0]), 1)
            r[f"thermonet_{tag}_T_liq_K"] = round(float(cr[1]), 1)
            r[f"thermonet_{tag}_T_solvus_K"] = round(float(cr[2]), 1)
            if cr[2] > cr[0] + 1e-3:
                n_solvus_viol += 1

    results.sort(key=lambda x: (x["mc"], x["name"]))
    def _metrics(pred_key, true_key):
        pairs = [(r[true_key], r[pred_key]) for r in results if r.get(pred_key) is not None]
        t, p = np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])
        rho, pv = stats.spearmanr(t, p)
        return {
            "n": len(pairs),
            "MAE_K": round(float(np.mean(np.abs(t - p))), 1),
            "RMSE_K": round(float(np.sqrt(np.mean((t - p) ** 2))), 1),
            "bias_K": round(float(np.mean(p - t)), 1),
            "spearman_r": round(float(rho), 4),
            "spearman_p": float(pv),
        }

    out = {
        "n_alloys": len(results),
        "n_solvus_gt_solidus_violations": n_solvus_viol,
        "vs_experimental_DSC_T_solidus": {
            "PyCalphad_openTDB": _metrics("calphad_T_sol_K", "exp_T_sol_K"),
            "ThermoNet_full_comp": _metrics("thermonet_full_T_sol_K", "exp_T_sol_K"),
            "ThermoNet_matched_tdb": _metrics("thermonet_matched_tdb_T_sol_K", "exp_T_sol_K"),
        },
        "vs_experimental_DSC_T_liquidus": {
            "PyCalphad_openTDB": _metrics("calphad_T_liq_K", "exp_T_liq_K"),
            "ThermoNet_full_comp": _metrics("thermonet_full_T_liq_K", "exp_T_liq_K"),
            "ThermoNet_matched_tdb": _metrics("thermonet_matched_tdb_T_liq_K", "exp_T_liq_K"),
        },
        "by_class_T_solidus_MAE_K": {
            mc: {
                "PyCalphad": round(float(np.mean([abs(r["exp_T_sol_K"] - r["calphad_T_sol_K"]) for r in results if r["mc"] == mc and r["calphad_T_sol_K"]])), 1),
                "ThermoNet_full": round(float(np.mean([abs(r["exp_T_sol_K"] - r["thermonet_full_T_sol_K"]) for r in results if r["mc"] == mc])), 1),
                "ThermoNet_matched": round(float(np.mean([abs(r["exp_T_sol_K"] - r["thermonet_matched_tdb_T_sol_K"]) for r in results if r["mc"] == mc])), 1),
            }
            for mc in ("steel", "nickel_superalloy", "aluminum")
        },
        "alloys": results,
    }
    out_p = BASE_DIR / "results/commercial_thermal_18alloys.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "alloys"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
