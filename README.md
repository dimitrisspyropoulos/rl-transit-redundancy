# rl-transit-redundancy

**Investigating Cost and Resilience in Transport Network via Reinforcement Learning**

Dimitrios Spyropoulos, Christina Iliopoulou  
Department of Civil Engineering, University of Patras, Greece

---

## Overview

This repository contains the code, data and results for a study on redesigning public transport networks to enhance path redundancy under operating budget constraints, using reinforcement learning (Q-learning).

A tabular Q-learning agent selects structural modifications (merging routes, shortening detours, swapping terminals, inserting transfer hubs) to an existing bus network, targeting passengers who depend on a single path. Two new indicators are used:

- **CEF2** (capped path redundancy): focuses the design on passengers without alternatives
- **Exposed demand**: the proportion of demand served by only one acceptable path

The method is applied to the Rivera benchmark network (Mauttone & Urquhart, 2009), a city of ~64,000 inhabitants in Uruguay with 84 nodes, 286 directed links (143 undirected connections) and 15 bus routes.

## Repository structure

```
rl-transit-redundancy/
├── README.md
├── LICENSE
├── requirements.txt
├── DATA_LICENSE                           # Rivera data provenance
├── code/
│   ├── v8.py                    # Main model: network, indicators, operators, Q-learning
│   ├── run_parallel.py          # Parallel execution of multiple runs (seeds × policies)
│   ├── parallel_worker.py       # Worker process for parallel execution
│   ├── seekallpaths.py          # Path enumeration (corrected version)
│   ├── seekallpaths_fast.py     # Fast path evaluation (identical results, ~4× faster)
│   ├── compare_rl_random.py     # Paired comparison RL vs random search + learning curves
│   ├── stress_test.py           # Stress tests (random + targeted link closures)
│   ├── stress_core.py           # Stress test evaluation core
│   └── compute_tables67.py      # Reproduce Tables 6–7 and Figure 8
├── data/
│   ├── RiveraTravel.txt         # Edge travel times (directed graph, 1-based node IDs)
│   ├── RiveraDemand.txt         # OD demand matrix (passengers/min, converted to 12h)
│   └── Rivera_coords.txt        # Node coordinates (latitude, longitude)
├── v8_parallel_batch_2026-10-01_*/        # Design results: seeds 42–44 (pilot)
├── v8_parallel_batch_2026-10-04_*/        # Design results: seeds 45–49 (final)
├── stress/                                # Initial stress tests (17 networks)
│   └── stress_2026-10-05_10-37-13/
└── stress_2027-01-01_33_networks/         # Complete stress tests (all 33 networks)
    ├── README_stress.md                   # Methodology and verification notes
    ├── stress_report.txt
    ├── stress_networks.csv
    ├── stress_summary.csv
    ├── stress_scenarios.csv
    ├── stress_vs_R0.csv
    └── verification/                      # Table 4 & 5 cross-validation scripts
```

## Requirements

See `requirements.txt` for tested versions. Core dependencies:

- Python ≥ 3.10 (tested with 3.12.16)
- NumPy ≥ 1.24
- Matplotlib ≥ 3.7
- SciPy ≥ 1.10 (optional, for Wilcoxon signed-rank tests)

## How to reproduce

### 1. Network design (RL + random baselines)

```bash
cd code
# Copy data files to the same directory
cp ../data/* .

# Pilot (seeds 42–44, used for development)
python run_parallel.py --seeds 42 43 44

# Final (seeds 45–49, no code changes after pilot)
python run_parallel.py --seeds 45 46 47 48 49
```

Each run executes three policies per seed:
- `rl`: 4 training episodes (200 steps/p) + 1 test episode (800 steps/p)
- `random`: 1600 steps/p (same total evaluations as RL)
- `random_short`: 800 steps/p (same search steps as RL test episode)

Budget levels are examined in sequence: p = 5%, 10%, 15%, 20%, with warm start.

**Expected runtime**: 2–4 hours on an 8-core machine (15 runs parallelised).

### 2. Stress tests

The default settings in `stress_test.py` cover all four budget levels and point to the repository root:

```bash
cd code
cp ../data/* .
python stress_test.py
```

Evaluates R₀ + 32 designed networks (8 seeds × 4 budget levels) under random (k = 1–10 closed links, 100 common scenarios per k) and targeted (passenger betweenness centrality) disruptions, following Iliopoulou, Makridis & Kouvelas (2025). New results are saved under `stress_<timestamp>/`. The folder `stress_2027-01-01_33_networks/` contains the verified execution used in the paper.

### 3. RL vs random comparison

```bash
python compare_rl_random.py \
  --rl ../v8_parallel_batch_2026-10-01_* ../v8_parallel_batch_2026-10-04_* \
  --random ../v8_parallel_batch_2026-10-01_* ../v8_parallel_batch_2026-10-04_*
```

### 4. Tables 6–7 and Figure 8

```bash
cd code
cp ../data/* .
python compute_tables67.py --results ..
```

Produces `spatial_exposure.csv` (Table 6: OD-category exposure and Gini coefficient), `sensitivity_theta.csv` (Table 7: CEF2 and exposure at θ = 0.25, 0.50, 0.75) and `figure8_spatial_exposure.eps/pdf/png`. No RL training is performed; the script loads the saved designs.

### Verification

Every log file should start with:
```
R0: ATT=17.7856 CEF=1.1977 CEF2=1.1827 exposure=68.08% cost=32101.84
```

Results are fully reproducible for the same seed (deterministic via `random.seed()` and `np.random.seed()`).

## Key results

| Budget level (p) | CEF2 (mean ± s.d.) | CEF (mean ± s.d.) | Exposed demand (%) | ATT change |
|:-:|:-:|:-:|:-:|:-:|
| R₀ | 1.183 | 1.198 | 68.1 | — |
| 5% | 1.469 ± 0.059 | 1.604 ± 0.114 | 36.6 ± 3.2 | +4.5% |
| 10% | 1.552 ± 0.064 | 1.801 ± 0.149 | 32.0 ± 4.3 | +6.2% |
| 15% | 1.588 ± 0.058 | 1.941 ± 0.152 | 30.4 ± 3.9 | +6.8% |
| 20% | 1.634 ± 0.037 | 2.077 ± 0.111 | 27.5 ± 2.6 | +8.1% |

Values are mean ± sample standard deviation (n − 1) across eight independent RL runs (policy=rl, scenario=design, seeds 42–49). ATT change is relative to R₀ = 17.7856 min.

## Output files

### Design (`v8_parallel_batch_*/`)

| File | Description |
|---|---|
| `summary_all_runs_v8.csv` | One row per (policy, seed, p) — all metrics |
| `summary_mean_sd_v8.csv` | Mean ± s.d. per (policy, p) |
| `rl_vs_random_v8.txt` | RL wins, Wilcoxon test, per-p breakdown |
| `rl_vs_random_paired_v8.csv` | Each (seed, p) pair |
| `v8_<policy>_seed<N>_*/best_solutions_v8.json` | Designed networks (routes) |
| `v8_rl_seed<N>_*/Q_table.json` | Learned Q-table |

### Stress tests (`stress_2027-01-01_33_networks/`)

| File | Description |
|---|---|
| `README_stress.md` | Methodology, verification summary, reproducibility |
| `stress_report.txt` | Served demand by k, Spearman correlations |
| `stress_networks.csv` | Base indicators for all 33 networks |
| `stress_vs_R0.csv` | Paired comparison with R₀ |
| `stress_summary.csv` | Mean per (network, attack type, k) |
| `stress_scenarios.csv` | All 33,330 individual scenario results |
| `verification/` | Table 4 & 5 cell-by-cell cross-checks, validation logs |

### Supplementary results

| File | Description |
|---|---|
| `spatial_exposure.csv` | Spatial exposure analysis and demand-weighted Gini coefficients (Table 6) |
| `sensitivity_theta.csv` | Sensitivity analysis of exposure and CEF2 (Table 7) |

Both files contain verified results across all 33 networks.

## Parameters

All parameters are documented in `code/v8.py`:

| Parameter | Value | Description |
|---|---|---|
| `CEF_THETA` | 0.5 | Acceptability threshold for alternative paths |
| `CEF_CAP` | 2.0 | Upper bound on CEF2 (two independent paths) |
| `ATT_TOLERANCE` | 0.10 | Maximum travel time increase vs R₀ |
| `TRAIN_EPISODES` | 4 | Training episodes |
| `TRAIN_STEPS` | 200 | Steps per budget level per training episode |
| `EPS_START` / `EPS_MIN` | 0.30 / 0.05 | Exploration rate (start / end) |
| `GAMMA` | 0.90 | Discount factor |
| `c_km` / `c_h` | 0.8 / 18.0 | Operating cost (€/veh-km, €/veh-h) |
| `e_km` | 1.2 | Energy consumption (kWh/veh-km) |

## Data sources

The Rivera benchmark network is from:

> Mauttone, A. & Urquhart, M.E. (2009). A route set construction algorithm for the transit network design problem. *Computers & Operations Research*, 36(8), 2440–2449. [doi:10.1016/j.cor.2008.09.014](https://doi.org/10.1016/j.cor.2008.09.014)

The data are redistributed for research reproducibility. See [DATA_LICENSE](DATA_LICENSE) for provenance and terms.

## Citation

If you use this code or data, please cite:

```bibtex
@article{spyropoulos2027transit,
  title   = {Investigating Cost and Resilience in Transport Network via Reinforcement Learning},
  author  = {Spyropoulos, Dimitrios and Iliopoulou, Christina},
  journal = {Public Transport},
  year    = {2027},
  note    = {Submitted}
}
```

## License

MIT License — see [LICENSE](LICENSE).
