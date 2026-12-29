# ThermoPro

Code for **Coupling neural CALPHAD thermodynamics with process graphs for multistage alloy design**.

ThermoPro is a two-stage neural architecture for structural alloy property prediction and screening:

- **ThermoPro-Eq** (Stage 1, 3.37M parameters): an edge-biased graph transformer pretrained on 42,653 assessed-domain, carbide-resolved CALPHAD equilibrium trajectories across four open thermodynamic databases (`mc_fe`, `mc_ni`, `mc_al`, and COST 507).
- **ThermoPro** (Stage 2, 1.08M trainable parameters; 4.45M total): couples frozen ThermoPro-Eq phase representations to a process-graph and BatchEnsemble predictor with missing-temperature masking, quench phase-state retention, constitutive heads (Hall-Petch, work-hardening ordering `UTS >= YS`), and a homologous thermal envelope gate.

## Repository Layout

```text
ThermoPro/
├── thermopro/                  # Core Python package
│   ├── phase_channels.py       # 8-channel CEF phase taxonomy and interstitial carbide routing
│   ├── graph_layers.py         # Element interaction and process trajectory graph modules
│   ├── models.py               # ThermoProEq and ThermoPro architectures
│   ├── batch_utils.py          # Tensor bank collation and grouped splitting utilities
│   ├── training.py             # Stage-2 training loop, tabular alignment, and conformal calibration
│   ├── metrics.py              # Regression, pairwise route regret, bootstrap, and Winkler metrics
│   └── tdb_domain.py           # Pairwise Redlich-Kister domain-of-applicability parser
├── scripts/                    # Reproducible end-to-end experiment scripts
│   ├── 01_recompute_calphad_carbides.py
│   ├── 02_pretrain_thermopro_eq.py
│   ├── 03_verify_literature_records.py
│   ├── 04_build_alloyproc_dataset.py
│   ├── 05_train_thermopro.py
│   ├── 06_train_tabular_baselines.py
│   ├── 07_run_quench_ablation.py
│   ├── 08_eval_benchmarks_and_highT.py
│   ├── 09_eval_external_prospective.py
│   ├── 10a_eval_calphad_zeroshot.py
│   ├── 10b_eval_commercial_solidus.py
│   ├── 11_run_alloy_route_screening.py
│   ├── 12a_plot_main_and_si_figures.py
│   ├── 12b_plot_architecture_fig1.py
│   └── 12c_export_source_data.py
├── configs/paths.yaml          # Default relative paths for data, checkpoints, and outputs
├── assets/vesta/               # Crystallographic CIFs and unit-cell renders (Figs. 2 and 5)
├── environment.yml             # Conda environment specification
├── requirements.txt            # Pip dependency list
├── CITATION.cff                # Citation metadata
└── LICENSE                     # MIT License
```

## Installation

Python 3.10+ with PyTorch (CUDA recommended for training and batch screening) is required.

```bash
conda env create -f environment.yml
conda activate thermopro
```

Or install Python dependencies into an existing PyTorch environment:

```bash
pip install -r requirements.txt
```

## Data and Pretrained Checkpoints

The curated datasets, assessed CALPHAD trajectory bank, pretrained `ThermoPro-Eq` weights, and `Source_Data.xlsx` are archived on Figshare (DOI: `10.6084/m9.figshare.35509729`).

After downloading and extracting the Figshare archives into `data/`, `checkpoints/`, and `results/`, the expected layout is:

```text
ThermoPro/
├── data/
│   ├── calphad_tdbs/           # Open TDB files (MatCalc open Fe/Ni/Al + COST 507)
│   ├── calphad_pretrain/       # 42,653 assessed trajectories (.npz, .pt, .jsonl)
│   └── alloyproc/              # Curated AlloyProc graphs, splits, metadata, and external cohort
├── checkpoints/                # Pretrained ThermoPro-Eq weights (.pt)
└── results/                    # Saved evaluation JSON/NPZ outputs and Source_Data.xlsx
```

Third-party copyrighted journal full-text XML articles are not redistributed; every record in `AlloyProc` retains its publication DOI and structured provenance metadata.

## Quickstart: Loading ThermoPro-Eq

```python
from thermopro import ThermoProEq, PHASE_CHANNELS

model, ckpt = ThermoProEq.from_checkpoint("checkpoints/thermopro_eq_production.pt")
print(f"Loaded ThermoPro-Eq ({sum(p.numel() for p in model.parameters()):,} parameters)")
print("Phase channels:", PHASE_CHANNELS)
```

## Reproducing Paper Workflows

All scripts run from the repository root with relative paths (see `configs/paths.yaml` or `--help` on each script):

```bash
# 1. Stage-1 CALPHAD pretraining (requires data/calphad_pretrain/)
python scripts/02_pretrain_thermopro_eq.py --help

# 2. Build AlloyProc graph dataset and strict DOI+composition splits
python scripts/04_build_alloyproc_dataset.py --help

# 3. Train ThermoPro and aligned tabular/conformal baselines
python scripts/05_train_thermopro.py --help
python scripts/06_train_tabular_baselines.py --help

# 4. Five-seed quench-retention ablation and elevated-temperature / external evaluations
python scripts/07_run_quench_ablation.py --help
python scripts/08_eval_benchmarks_and_highT.py --help
python scripts/09_eval_external_prospective.py --help

# 5. Zero-shot PyCalphad / commercial solidus checks and 2x2 screening
python scripts/10a_eval_calphad_zeroshot.py --help
python scripts/10b_eval_commercial_solidus.py --help
python scripts/11_run_alloy_route_screening.py --help

# 6. Regenerate publication figures and Source_Data.xlsx from saved results
python scripts/12a_plot_main_and_si_figures.py
python scripts/12b_plot_architecture_fig1.py
python scripts/12c_export_source_data.py
```

## Hardware Requirements

- Stage-1 pretraining (`ThermoPro-Eq`, 42,653 trajectories): single NVIDIA RTX 4090 / A100 GPU (~15 min).
- Stage-2 training (`ThermoPro`, 3-seed benchmarks across 21 splits): single GPU (~2 h total).
- PyCalphad `pdens=4000` recomputations (13,428 C/N/B trajectories or 179 co-design checks): multi-core CPU (`pycalphad >= 0.10.4`).
- Optional literature XML verification (`scripts/03_verify_literature_records.py`): requires a local vLLM server running `Qwen/Qwen2.5-14B-Instruct` and, if fetching publisher XMLs directly, an authorized API key set via the `ELSEVIER_API_KEY` environment variable.

## Citation

If you use this code, model weights, or curated datasets, please cite:

```bibtex
@article{xu2026thermopro,
  title={Coupling neural CALPHAD thermodynamics with process graphs for multistage alloy design},
  author={Xu, Congsheng and Xu, Lixiang and Yu, Peiyuan},
  year={2026},
  note={Manuscript submitted}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
