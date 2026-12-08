# Part C protocol

Written 2026-12-07, before any Part C run. Baseline: tag `part-a-frozen`. Part B files and results are not changed.

## Question

On the harder 2-2-2 network, how reliably does each method reach validation accuracy >= 0.99, why does backpropagation get stuck, and which gives reliability more cheaply: a large EA population or backpropagation with random restarts?

## Setup

- Scripts set `HIDn = 2` in both modules after import, and `individual_size = 12` in the EA module (`part_c.py`, `load_part_c`). Project files are unchanged. Part C scripts never run in the same process as Part B scripts.
- Only the training and validation sets are used. `experiments/common.py` removes the test arrays before any run. No Part C step evaluates the test set.
- Settings are the Part B settings, tuned on the 2-4-2 network and not retuned: backpropagation batch 16, learning rate 0.3, momentum 0.9; EA population 30, 2 elites, tournament 5, BLX-0.5 with probability 0.7, initial scale 1, start step 0.3, minimum step 0.01. Stopping for all runs: target 0.99, budget 150,000 cost units, patience 30,000, `min_delta` 1e-4. Cost: 1 per training-set `fitness` call, 3 per backpropagation epoch.
- The frozen-code checks, run logging (a queued row per run, then one finished or error row), no overwriting, separate output folders and running without Git are the same as in Part B. Wall-clock time is not reported, so runs execute in parallel (6 workers by default).

## Runs

| Configuration | Method | Seeds | Runs |
| --- | --- | --- | --- |
| `bp` | `train(seed)` | 0-29 | 30 |
| `ea30` | `run_ea(seed)`, the main EA run | 0-29 | 30 |
| `ea200` | `run_ea(seed, pop_size=200)` | 0-29 | 30 |
| `ea1000` | `run_ea(seed, pop_size=1000)` | 0-29 | 30 |
| `restart` | `train(seed)` | 1000-1299 | 300 |

- Population 30 is the main EA result, not a separate set of runs. Only the population changes between EA sizes; tournament size, elites and the budget stay fixed, so selection pressure relative to the population differs.
- Seeds 1000-1299 are disjoint from the official seeds 0-29, the tuning seeds 100-139 and the timing warm-up seed 999.
- **Budget and patience.** The 150,000 budget and 30,000 patience apply unchanged to all three population sizes and to every restart. At population 1000 one generation costs 998 units, so the budget allows about 150 generations and the patience about 30. Median generations and stop reasons are reported for every configuration. The conclusions hold at this budget. A larger budget could only be a separate run labelled secondary.

## Restart groups

- Group g, for g = 0 to 29, holds seeds 1000+10g to 1009+10g. Within a group, runs are taken in seed order.
- **Kept network:** the run with the highest kept validation accuracy; ties go to the lower train RMSE of the kept network, then the lowest seed. A group succeeds if the kept network reaches validation accuracy >= 0.99.
- **Cost, all 10 (primary):** the sum of the cost spent by all 10 runs. This is the PDF's "run from 10 seeds, keep the best".
- **Cost, stopping at first success (secondary):** the sum up to and including the first run that reaches the target; if none does, all 10 runs. It comes from the same 300 runs.
- **ERT of restarts:** the summed group cost divided by the number of successful groups, for each cost definition. Stopping at the first success makes this an estimate of the single-run ERT from 300 runs instead of 30, so the all-10 figure is the more distinct one.
- The success rate over all 300 runs is also reported, as a descriptive extra.

## Statistics

- Success rates with exact (Clopper-Pearson) 95% intervals.
- ERT with a bootstrap 95% interval: 10,000 resamples with `default_rng(100)`, each entry resampled independently, whole groups for restarts, rank-based percentiles as in Part B. Failures are charged their full spend.
- Median and interquartile range of cost to target over 30 values (average of sorted values 15 and 16, quartiles values 8 and 23); infinite values shown as "not reached". For restarts with all 10 run, the group total cost is used.
- ERT ratios, EA at population 200 and 1000 over restarts (all 10, primary; stop at first success, secondary), with bootstrap intervals.
- No other tests.
- Entries compared: single-run backpropagation, EA 30, 200 and 1000, restarts (all 10) and restarts (stop at first success). The conclusion is by ERT, with the intervals shown.

## Hypotheses (written before running)

| # | Hypothesis | Informed by |
| --- | --- | --- |
| H1 | Single-run backpropagation succeeds in fewer than 30 of 30 runs | The PDF. Earlier results are all for 2-4-2 |
| H2 | The EA success rate at population 30 is at least backpropagation's | The proposal |
| H3 | EA success rate rises with population (non-decreasing, and 1000 above 30) while ERT does not fall monotonically from 30 to 200 to 1000 | The proposal |
| H4 | The share of successful restart groups is larger than the single-run success rate | Standard reasoning |
| H5 | Backpropagation with restarts (all 10 run) has a lower ERT than every EA population | **Informed by Part B**, where backpropagation was 364 times cheaper at 2-4-2 |
| H6 | The stuck run is nearly linear: its two hidden boundaries are within 15 degrees of parallel, and the loss has a barrier above 1e-6 on every line tested. Exploratory | The PDF's "around 0.89" and the proposal's D1 |

Each is reported as held or not held. H1-H5 are computed by `part_c_stats.py`, H6 by `part_c_stuck.py`.

## Stuck-run analysis

- **Selection, fixed now:** among the backpropagation runs on seeds 0-29 that did not reach the target, the one at the lower median kept validation accuracy (the value at sorted position (n-1)//2; ties: lowest seed). If none fails, the same rule on the 300 restart runs. If none fails anywhere, the report says there is no stuck run. The kept accuracy of every failed run is listed.
- **Network analysed:** the one `train()` returns (the best on validation), not the final iterate. The loss is the one `gradients()` differentiates, mean((O - T)^2), on the full training set. No validation or test data enters.
- **Curve:** train RMSE of the current network and kept validation accuracy against cost, from the logged history, with the other failed runs in the background.
- **Gradient norm:** of the full-batch gradient.
- **Saturation:** for each hidden and output unit, mean |activation|, share of training points with |activation| > 0.95, and mean 1 - activation^2.
- **Hidden boundaries:** the two lines w1*x1 + w2*x2 + b = 0, the acute angle between them, and the correlation of the two hidden activations. A second panel shows the training points in hidden space with the two output sign lines.
- **Hessian:** central differences of `gradients()`, steps 1e-4, 1e-5 and 1e-6, symmetrized. Eigenvalues are reported at 1e-5; a value is negative below -1e-6, near zero within 1e-6, and positive above. The report also gives the largest difference between steps and the asymmetry.
- **Line to a solved network:** straight lines from the stuck parameters to each of the first three successful backpropagation runs (lowest seeds among 0-29), each with its 8 equivalent versions (2 hidden-unit orders times 2 sign flips per unit, which leave the function unchanged), 201 points, training loss. A line has a barrier if its loss exceeds the stuck network's by more than 1e-6.
- **Caveats stated in the report:** a barrier on one line does not prove that no downhill path exists. A line without a barrier would show that the point is not a local minimum. The Hessian describes curvature at one point, and the kept network is not an exact critical point. Eigenvalues near zero leave the second-order test inconclusive. The lines depend on which solved networks are used.

## Pilot

- Seeds 100-104 (tuning seeds), 5 runs for each of `bp`, `ea30`, `ea200` and `ea1000`, with the settings above. They are run before the official runs, logged in `results/part_c_pilot.csv`, and not part of any official result.
- Reported: stop reason, cost, steps, longest gap without progress and best validation accuracy of each run; microseconds per cost unit and the cost of a capped run; the file size per run and the projected size of the official runs; whether failed runs sit near 0.89; and whether one seed per configuration reruns identically.
- **Population-1000 check:** if more than half of the `ea1000` pilot runs (3 or more of 5) hit the budget cap while the best validation accuracy rose within the last 30,000 units, work stops and the decision on the budget is made with the owner. Otherwise the budget stays as written. The outcome is recorded in a dated addendum before the official runs.
- **Storage:** full histories are saved for all official runs of `bp`, `ea30`, `ea200` and `ea1000`, and for the chosen stuck run. If the projected size of the saved Part C runs exceeds about 50 MB, restart runs keep their logged summary values and a history thinned to every 100th row (and the last row), by setting `RESTART_HISTORY_STEP = 100` in `part_c.py` before the official runs. Cost to target is always computed from the full history at run time and logged; thinning changes only what is saved.

## Figures and outputs

Every figure and table states its seeds.

| Script | Output |
| --- | --- |
| `part_c.py pilot`, `part_c.py main` | `results/part_c_pilot*.csv`, `results/part_c_pilot_report.txt`, `results/part_c.csv`, `results/part_c/` |
| `part_c_stats.py` | `results/part_c_summary.csv`, `part_c_comparison.csv`, `part_c_groups.csv`, `part_c_failed_runs.csv`, `part_c_report.txt` |
| `part_c_stuck.py` | `results/part_c_stuck_*.csv`, `results/part_c_stuck_report.txt` |
| `part_c_figures.py` | `figures/part_c_ecdf`, `part_c_stuck_curve`, `part_c_stuck_boundary`, `part_c_stuck_line` (PDF and PNG) |

## Limitations

- Validation accuracy is used both to stop and select, and to define success.
- The settings were tuned on the 2-4-2 network and are used unchanged on 2-2-2.
- Population sizes are compared at one fixed budget, and the generations available fall as the population grows.
- The stuck-run analysis is of one run and one kept network, with the caveats above.
- Population 30 is shared with the main EA runs, so those 30 runs are not independent of the population comparison.

## Commands

Run from the project folder after committing. Reproduction in another folder uses `NEECAI_OUTPUT` and `NEECAI_SOURCE`, as in `README.md`.

```
python experiments/part_c.py selftest
python experiments/part_c_stats.py selftest
python experiments/part_c_stuck.py selftest
python experiments/part_c_figures.py selftest --out <folder outside the repository>
python experiments/part_c.py pilot
python experiments/part_c.py main
python experiments/part_c_stats.py
python experiments/part_c_stuck.py
python experiments/part_c_figures.py
```

## Addendum, 2026-12-07: pilot outcome

The pilot ran before any official run (20 runs, tuning seeds 100-104, 2-2-2 network, Part B settings; `results/part_c_pilot_report.txt`). It changes no setting, seed, definition or hypothesis.

- **Population-1000 check:** 0 of 5 runs hit the budget cap while the best validation accuracy rose within the last 30,000 units, so it did not trigger. Option A stands: 150,000 and 30,000 for all three population sizes.
- **Stop reasons in the pilot:** backpropagation 2 target and 3 patience; EA population 30: 3 patience and 2 budget; population 200: 1 target and 4 budget; population 1000: 4 target and 1 budget. Patience rarely ended the larger populations, so a failure at 200 or 1000 means "not reached within about 757 or 150 generations".
- **Storage:** the projected size of the saved official runs with full histories is 22 MB, under the 50 MB limit, so `RESTART_HISTORY_STEP` stays 1 and all histories are saved in full.
- **Plumbing:** one rerun per configuration was identical to the saved run in history and weights.

## Addendum, 2026-12-08: files moved

The repository was reorganised after the results were final. This file moved from `experiments/part_c_protocol.md` to `docs/protocols/part_c.md`. Scripts, results and figures moved into per-part folders, and commands now use `python -m experiments.<part>.<script>` from the project folder. The text above is unchanged, so the paths in it are the paths at the time of writing. Old and new paths are listed in `docs/migration_map.md`. No setting, seed, rule or result changed.

Addendum (2026-12-08, documentation moved again): after this, `docs/migration_map.md` moved to `docs/archive/migration_map.md`, and `docs/starter/` to `docs/assignment/starter/`. The text above is unchanged. See `docs/archive/migration_map.md`.
