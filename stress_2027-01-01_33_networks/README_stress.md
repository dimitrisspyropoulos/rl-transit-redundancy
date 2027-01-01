# Rivera – stress tests for all 33 networks

Executed 1 January 2027 against the user-supplied rivera_v8_1.zip and article Arthro_PublicTransport_EN_v8.docx. No network design or reinforcement learning was rerun or changed.

## Experimental settings

- Existing R0, and policy=rl, seeds 42–49, for p=0.05, 0.10, 0.15, 0.20: 33 networks.
- Original saved best_solutions_v8.json inputs; original stress_core.py performs base evaluation and passenger betweenness rankings.
- K_LIST = 1..10; N_RANDOM = 100; SCENARIO_SEED = 2025; one targeted scenario per k per network.
- Short-turning and the original path-assignment rule (up to two transfers) are unchanged.
- 33,000 random and 330 targeted cases: 33,330 total, all newly evaluated.

## Accuracy and verification

The initial unmodified Python execution was stopped after a slow partial run. The complete execution used an accelerated C++ implementation of the scenario-only path evaluation, preserving the original 0–2-transfer enumeration, route ordering, transfer-stop ordering, path-time computation and route cutting. Three-transfer-only trips cannot be served under the original criterion; calculations of disruption-time CEF/CEF2 are not required for the exported scenario metrics. Unhandled implementation cases fall back to the original Python evaluator. Baseline metrics, targeted rankings, scenario generation, aggregation and plotting use the supplied Python implementation. No design algorithm was changed.

Validation:
- 72 original vs accelerated test scenarios before the full run: served demand exact; maximum E error 1.39e-17, ATT error 7.11e-15.
- All 17,170 original archived scenarios (17 networks): served demand exact; maximum E error 1.11e-16, ATT error 1.42e-14.
- 480 newly run independent original-Python scenarios on the previously missing 16 networks (320 random, all 160 targeted): maximum absolute differences served_pct 1.42e-14, E 9.71e-17, ATT 1.07e-14.
- Base indicators of all 32 designed networks agree with per-seed design CSVs to within 3e-14.

## Paper tables

Table 4: 52/54 numerical cells agree after rounding. For targeted disruptions p=15%, change Average gain from +33.8% to +33.9% (33.859458% unrounded) and Max. gain from +86.6% to +86.8% (86.808711%, k=9). All service-demand levels and below-R0 counts agree. The rounded article claim “up to 87%” still holds.

Table 5: 16/16 correlation cells agree at the manuscript's two-decimal precision. No revisions are required.

For Table 4, relative group gain at each k is 100 × (mean served demand across eight networks − R0 served demand) / R0 served demand. Average gain is the arithmetic mean of the ten group gains; Max. gain is the maximum of them. Below R0 counts seed × k combinations with mean served demand below R0. The original stress_report.txt uses a different metric for relative random gains (mean of paired scenario-wise relative gains, not the ratio of group means); use verification/table4_recomputed.csv for the article.
For Table 5, use Spearman ranks across all 33 networks. Within-p correlations rank all 32 designed networks and center the ranks of both variables around each budget-level mean before Pearson correlation. See verification/table5_recomputed.csv for unrounded results.

## Files

- stress_2027-01-01_33_networks/: complete raw outputs, original-style report and plots. This is the new result folder to publish, preserving the previous 17-network folder.
- verification/: cell-by-cell comparisons, full-precision values, validation of 480 cases, scripts, execution logs.
- The article and the online repository were not modified.

## Reproducibility

Use a fresh extraction of rivera_v8_1.zip. Copy the supplied verification/stress_test.py into rivera_v8_1/ alongside stress_core.py, seekallpaths_fast.py, seekallpaths.py, v8.py, Rivera data and the saved results folders. This script differs from the original in P_LEVELS and WORKERS only. Running `python stress_test.py` reproduces the full calculation in the original implementation (slower). For the validated accelerated execution, also copy fast_stress.cpp, fast_runner.py and run_fast.py next to that script, compile and run:

```bash
g++ -O3 -std=c++17 -shared -fPIC fast_stress.cpp -o fast_stress.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_fast.py
```

Tested on Linux, Python 3.12.16, g++ 14.2.0. The accelerated implementation is a supplemental reproduction tool, not a change to the original research code; the unmodified evaluator can be used independently.

Input SHA-256:
- rivera_v8_1.zip: 361b6d67762b4a4350bf34f182eed361bfc7c4cabf801bb5c5fcd278253ae88f
- Arthro_PublicTransport_EN_v8.docx: 55b0ce37b1b023997f69edfc90dc2aab7751f3c99ae293a9765dbd5f62d53fb1
