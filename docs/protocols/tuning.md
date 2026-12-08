# Tuning protocol

Written 2026-12-03, before the first tuning run in this repository. Baseline commit: `72ef43d` (Part A).

## Scope

Tuning of backpropagation and the EA on the 2-4-2 network. Only the training and validation sets are used: `experiments/common.py` removes the test arrays from both modules before any run. All tuning seeds are 100 or higher; seeds 0-29 are not used. No Part B, C or D runs belong to this protocol.

## Held fixed for both methods

| Setting | Value |
| --- | --- |
| Network | 2-4-2 |
| Target | validation accuracy >= 0.99 |
| Budget (`max_cost`) | 150,000 cost units |
| Patience (`patience_cost`) | 30,000 cost units |
| `min_delta` | 1e-4 on train RMSE |

Also fixed: `init_params` and a constant learning rate for backpropagation; BLX alpha 0.5 and `sigma_min` 0.01 for the EA. The neuron-aware crossover variant is excluded.

## Search space

Each method gets 18 settings, the same seeds, the same budget and the same number of finalists.

### Backpropagation: the full grid

Batch {16, 32, 600} x learning rate {0.03, 0.1, 0.3} x momentum {0, 0.9}. `B00` is the starting setting. `B01`-`B17` follow the grid order (batch, then learning rate, then momentum), skipping the starting setting.

| ID | Batch | Learning rate | Momentum |
| --- | --- | --- | --- |
| B00 | 32 | 0.1 | 0.9 |
| B01 | 16 | 0.03 | 0 |
| B02 | 16 | 0.03 | 0.9 |
| B03 | 16 | 0.1 | 0 |
| B04 | 16 | 0.1 | 0.9 |
| B05 | 16 | 0.3 | 0 |
| B06 | 16 | 0.3 | 0.9 |
| B07 | 32 | 0.03 | 0 |
| B08 | 32 | 0.03 | 0.9 |
| B09 | 32 | 0.1 | 0 |
| B10 | 32 | 0.3 | 0 |
| B11 | 32 | 0.3 | 0.9 |
| B12 | 600 | 0.03 | 0 |
| B13 | 600 | 0.03 | 0.9 |
| B14 | 600 | 0.1 | 0 |
| B15 | 600 | 0.1 | 0.9 |
| B16 | 600 | 0.3 | 0 |
| B17 | 600 | 0.3 | 0.9 |

### EA: 18 of 324 combinations

`E00` is the starting setting. The other 17 were drawn with `default_rng(100)` so that each value of a three-value setting appears 6 times and each value of a two-value setting 9 times.

| ID | Population | Init scale | Tournament | Crossover | Start step | Elites |
| --- | --- | --- | --- | --- | --- | --- |
| E00 | 50 | 1 | 3 | 0.7 | 0.3 | 2 |
| E01 | 30 | 2 | 5 | 0.7 | 1 | 2 |
| E02 | 30 | 1 | 5 | 0.7 | 1 | 1 |
| E03 | 30 | 2 | 2 | 0.7 | 0.1 | 1 |
| E04 | 30 | 1 | 5 | 0.7 | 0.3 | 2 |
| E05 | 50 | 0.5 | 2 | 0 | 0.1 | 1 |
| E06 | 100 | 2 | 3 | 0 | 0.3 | 1 |
| E07 | 50 | 2 | 5 | 0 | 0.1 | 1 |
| E08 | 50 | 1 | 3 | 0.7 | 0.3 | 1 |
| E09 | 50 | 0.5 | 5 | 0 | 1 | 2 |
| E10 | 100 | 0.5 | 2 | 0.7 | 0.3 | 2 |
| E11 | 100 | 1 | 3 | 0 | 0.1 | 1 |
| E12 | 100 | 2 | 5 | 0 | 1 | 2 |
| E13 | 30 | 0.5 | 2 | 0 | 0.3 | 2 |
| E14 | 100 | 1 | 3 | 0 | 1 | 2 |
| E15 | 30 | 0.5 | 3 | 0 | 0.1 | 1 |
| E16 | 100 | 2 | 2 | 0.7 | 0.1 | 2 |
| E17 | 50 | 0.5 | 2 | 0.7 | 1 | 1 |

**Limitation.** Backpropagation's search space is covered completely (18 of 18). The EA's is covered 18 of 324 (5.6%). Tuning effort is equal; coverage is not.

## Stages

| Stage | Content | Runs per method | Seeds |
| --- | --- | --- | --- |
| 0 | Pilot: starting setting | 10 | 100-109 |
| 1 | Screening: the other 17 settings | 170 | 100-109 |
| 2 | Final: starting setting plus the 4 best other settings from screening | 150 | 110-139 |
| repro | The winner, rerun on seed 110 and compared bit for bit with its stage 2 run | 1 | 110 |

## Pilot stop rule

Stage 1 does not start, and the group decides what to change, if for either method:

- no run succeeds;
- any run ends at the budget cap;
- a successful run needs more than 75,000 units;
- a successful run goes more than 15,000 units without progress.

A change of budget or patience applies to both methods, and the pilot is then rerun and logged.

## Definitions

- **Success:** the run reaches validation accuracy >= 0.99. Cost to target is the cost at the first history row where it does.
- **ERT:** all cost spent by a setting's runs, divided by its number of successes. No successes means infinite ERT.
- **Progress:** higher best validation accuracy, or train RMSE lower than at the last RMSE progress by more than `min_delta`.
- **Stop reason:** `target`; otherwise `budget` if another step would exceed the cap; otherwise `patience`.

## How the winner is chosen

1. Screening (seeds 100-109) ranks settings by lowest ERT. Ties go to higher success rate, then lower median cost to target among successful runs. Settings with no successes rank by higher median best validation accuracy, then lower median train RMSE of the kept network. The lowest ID breaks any remaining tie.
2. The winner has the lowest ERT on seeds 110-139 only, with the same tie rules. Screening results are not pooled in, because they selected the finalists.
3. ERT alone decides. There is no success-rate threshold. Success rates are reported beside every ERT.
4. Each finalist gets a bootstrap 95% interval for ERT: 10,000 resamples of its 30 runs with `default_rng(100)`, rank-based percentiles. The interval does not change the choice.
5. A winner at the lowest or highest value of a three-value setting (batch, learning rate, population, init scale, tournament, start step) is reported as such. The search space is not extended without the group's approval, and any extension gives both methods equally many new settings.
6. Test data and wall time play no part.

## Logging and environment

- `results/tuning.csv` holds one row per run, including reruns and runs that raise an error, with every setting, the outcome, the Python version, the NumPy version and the git commit hash.
- `results/tuning/` holds each run's history and kept weights.
- `results/tuning_summary.csv` is regenerated from the log.
- `tune.py` refuses to run while `experiments/`, the project files, the checker or the data have uncommitted changes.
- Runs are executed in parallel (6 workers by default), with numerical library threads set to 1 per worker before NumPy is imported. Wall times in the log are measured under this load and are not the wall times for Part B.
- A resumed search skips runs already logged as successful executions. A run killed from outside leaves no row.

## Earlier runs that are not in the log

- **Externally reported sanity pilot** (run outside this repository, Python 3.13.18, NumPy 2.5.3): both starting settings on seeds 100-109. All runs reached 0.99; backpropagation cost to target 18-45, EA 2,690-6,290. These figures are reported to us, were not reproduced from this repository before this protocol was written, and are not added to `tuning.csv`.
- **Code audit and timing** in this repository before this protocol: short runs on seed 9999 with the target disabled, used to check cost accounting and run time. No accuracy was printed.
- `check_solution.py` runs both starting settings on seed 0 and prints the validation accuracy. Those results are not used for tuning.

## Starting code

Compared on 2026-12-03, before the first tuning run, with the files in `docs/starter/`, which the group states are unmodified copies of the starter files first received.

| Item | Result |
| --- | --- |
| `check_solution.py`, `moons_splits.npz` | byte-identical |
| Module docstrings, imports, data loading, `train_set`, `valid_set`, `test_set`, topology line, `__main__` block (both files) | identical |
| `project_mlp.py`: `targets`, `init_params`, `forward`, `rmse`, `accuracy` | identical |
| `project_ea.py`: `individual_size`, `targets`, `forward`, `accuracy`, `fitness` | identical |
| `project_mlp.py`: `gradients`, `train` | implemented; `train` gained keyword-only settings with defaults |
| `project_ea.py`: `run_ea` | implemented, with keyword-only settings with defaults |
| `project_ea.py`: `tournament`, `blend_crossover`, `make_child` | added |

The comparison matched top-level definitions by name, comparing their syntax trees and source lines, and compared the checker and data file byte for byte.

## After tuning

The winners are reported to the group. Defaults in `train()` and `run_ea()` change only after approval, followed by `python check_solution.py`.

## Commands

Run from the repository root, after committing.

```
python experiments/tune.py 0
python experiments/tune.py 1
python experiments/tune.py 2
python experiments/tune.py repro
python experiments/tune.py report
```

## Addendum, 2026-12-03: decision and freeze

The text above is the protocol as committed before the first run. This addendum records what happened afterwards.

### Runs

Stages 0, 1, 2 and repro logged 662 runs on seeds 100-139 at commit `6328c96`, with Python 3.15.2 and NumPy 2.5.5, without execution errors. No pilot stop rule triggered. The pilot's cost ranges (backpropagation 18-45, EA 2,690-6,290) equal the externally reported ones. Both repro runs were identical to their stage 2 runs.

### Decision

The group adopted the winners of the pre-registered rule as the new defaults.

| Method | Winner | Changed defaults | Final successes | ERT | Bootstrap 95% |
| --- | --- | --- | --- | --- | --- |
| Backpropagation | `B06` | `batch_size` 32 to 16, `lr` 0.1 to 0.3 | 30/30 | 19.0 | 16.1-22.4 |
| EA | `E04` | `pop_size` 50 to 30, `tournament_size` 3 to 5 | 30/30 | 4,115.2 | 2,764.7-6,203.1 |

No other default changed. The budget stays at 150,000 cost units and the patience at 30,000.

### Limitations

- **Range edges.** `B06` has the smallest batch size and the largest learning rate searched. `E04` has the smallest population and the largest tournament size searched. Better settings may lie outside either range. The group decided not to extend the search.
- **Coverage.** The EA search covered 18 of 324 combinations (5.6%), against 18 of 18 for backpropagation.
- **Close runners-up.** The intervals of `B06` and `B11` (ERT 21.3, 16.4-27.3) overlap heavily, as do those of `E04` and `E09` (ERT 4,173.2, 3,069.2-5,566.8). The rule selects a winner without showing that it is better than the runner-up.
- **Gain over the starting setting.** The interval of `E04` overlaps that of `E00` (ERT 6,365.2, 4,709.2-8,394.0). The interval of `B06` lies below that of `B00` (ERT 60.3, 35.2-92.6).
- **Budget.** The 4 failed runs among the 662 (`B12`, `E01`, `E12`, `E17`, one each) all ended at the budget cap. Patience ended none.

### Change to the scripts after tuning

The guard in `tune.py` that required the starting settings to equal the defaults was replaced. The script now requires every keyword setting of `train()` and `run_ea()` to be passed explicitly, so `B00`, `E00` and all other settings do not depend on the defaults. No setting, seed or selection rule changed.

A `freeze` stage was added. At commit `1ad0496` it logged 4 runs, bringing the log to 666 rows:

- `train(110)` and `run_ea(110)`, called with no settings, were identical in history and weights to the saved `B06` and `E04` stage 2 runs.
- `B00` and `E00` on seed 100, passed explicitly under the new defaults, were identical to their saved stage 0 runs.

`results/tuning_summary.csv` was then deleted and regenerated from `results/tuning.csv` with `python experiments/tune.py report`, which trains nothing. It was byte-identical to the earlier file. `python check_solution.py` passed all checks with the new defaults.

## Addendum, 2026-12-04: running without Git and never overwriting results

Made after tuning and after the Part B runs. It changes no setting, seed, selection rule or result.

- Without Git, `tune.py` verifies the project files, the checker and the data against the SHA-256 hashes of `part-a-frozen` stored in `experiments/common.py`, and logs the commit as `unavailable`. With Git, its checks are unchanged. The tuning runs themselves were made at the commits named above, before the new defaults; `tune.py` passes every setting explicitly.
- Existing results are never overwritten. `tune.py report` refuses if `results/tuning_summary.csv` exists in the output folder, so reproduction uses a separate folder (`NEECAI_OUTPUT`, `NEECAI_SOURCE`). The commands are in `README.md`.

## Addendum, 2026-12-08: files moved

The repository was reorganised after the results were final. This file moved from `experiments/tuning_protocol.md` to `docs/protocols/tuning.md`. Scripts, results and figures moved into per-part folders, and commands now use `python -m experiments.<part>.<script>` from the project folder. The text above is unchanged, so the paths in it are the paths at the time of writing. Old and new paths are listed in `docs/migration_map.md`. No setting, seed, rule or result changed.

Addendum (2026-12-08, documentation moved again): after this, `docs/migration_map.md` moved to `docs/archive/migration_map.md`, and `docs/starter/` to `docs/assignment/starter/`. The text above is unchanged. See `docs/archive/migration_map.md`.
