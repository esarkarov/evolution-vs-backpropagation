# Part D protocol

Written 2026-12-08, before any Part D run. Baseline: tag `part-a-frozen` for Part A; tag `part-d-copies-frozen` for the two step copies. Part A, tuning, Part B and Part C files and results are not changed.

## Question

If the hidden tanh is replaced by a step, what can each method change, and how well does each reach validation accuracy >= 0.99 on the 2-4-2 network?

## Files and frozen-code checks

- `project_mlp_step.py` and `project_ea_step.py` are copies of the frozen originals, `HIDn = 4`, `individual_size = 22`. They differ from the originals only by `step = lambda z: np.where(z > 0, 1.0, -1.0)`, the hidden activation in `forward`, and in the backpropagation copy by `step_derivative = lambda z: np.zeros_like(z)` (the true derivative of the step, taken as 0 at z = 0), which `gradients` uses for the hidden layer. `forward`, `gradients` and the hidden activation are changed because the assignment requires it; the originals are unchanged.
- `part_d.py` stores the SHA-256 of both copies (line endings normalized) and the list of allowed substitutions. Before any run it checks the copies against the hashes, rebuilds each copy from its original with the substitutions and requires equality, and, with Git, compares them with the tag `part-d-copies-frozen` and requires them to be committed. The Part A hash and tag checks and the "experiments/ committed" check of Part B run as before. Without Git the hashes are used and the commit is logged as `unavailable`.
- `check_solution.py` cannot check the copies (it imports the originals by name) and is not changed. The copies are checked by `part_d.py selftest` and `part_d_checks.py`.
- Test arrays are removed from every module after import. No step before the test script uses the test set.

## Why the finite-difference check is not meaningful

The loss is piecewise constant in `Wih` and `bh`. A central difference there is 0 unless a point crosses a threshold inside the step, where it jumps by a fixed amount divided by twice the step and grows without bound as the step shrinks. The zero gradient therefore "matches" trivially, and a pass says nothing. The check of `check_solution.py` is valid only for `Who` and `bo`. `part_d_checks.py` reports: the output-layer check (valid), the exactly zero hidden gradient, the zero hidden differences at the initial point, and the 1/step growth at a constructed crossing.

## Methods and seeds

20 seeds per method, seeds 0-19, Part B settings and stopping (backpropagation batch 16, learning rate 0.3, momentum 0.9; EA population 30, 2 elites, tournament 5, BLX-0.5 with probability 0.7, initial scale 1, start step 0.3, minimum step 0.01; target 0.99, budget 150,000, patience 30,000, `min_delta` 1e-4). Cost: 1 per training-set `fitness` call, 3 per backpropagation epoch. No retuning. Wall time is not reported, so runs execute in parallel (6 workers).

| Config | Role | Network | Gradient | Weights that can change |
| --- | --- | --- | --- | --- |
| `bp_step` | main | step | true derivative (0) | `Who`, `bo` only |
| `ea_step` | main | step | none | all 22 genes |
| `bp_frozen` | diagnostic | tanh | hidden gradients zeroed | `Who`, `bo` only |
| `bp_ste` | bonus | step forward | derivative 1 through the step, unclipped | all 22 (the gradient is a biased estimate, not the true gradient) |

- `bp_frozen` uses the original tanh network with the hidden-layer gradients set to zero, with the same seed, initial weights and batch order as `bp_step`. It tests whether a failure of `bp_step` comes from the frozen hidden layer or from step features being worse than tanh features. It is a diagnostic, not a competitor.
- `bp_ste` is a bonus on the same seeds. The variants are applied at run time by `part_d_variants.py`; no extra root files.
- Backpropagation starts with zero hidden biases, so all four hidden step boundaries pass through the origin, while the data centre is near (0.49, 0.24). The EA starts with all genes drawn from N(0, 1).
- Reference rows, not rerun: tanh backpropagation and tanh EA on seeds 0-19 of the saved Part B runs (same code and seeds, a subset of 0-29).

## Verified properties (not hypotheses)

Under the true derivative, `gradients` returns exactly zero for `Wih` and `bh`, so those weights and their momentum never change. This is checked, not tested statistically:

- **P1** `bp_step`: in all 20 runs the kept `Wih` and `bh` are exactly equal to their initial values (`np.array_equal` against `init_params(default_rng(seed))`, logged per run as `hidden_unchanged`), and `Who` and `bo` differ from their initial values.
- **P2** `bp_frozen`: the same.

If either fails in any run, it is a bug: work stops and is reported; no number is used.

## Weight movement

Per run and weight group (`Wih`, `bh`, `Who`, `bo`): L2 distance between the kept network and its start, the maximum absolute change, an exact-equality flag, and the RMS of the kept values.

- Backpropagation variants: the start is rebuilt from `init_params(default_rng(seed))`.
- EA: there is no single start. The start is the member of the initial population (rebuilt from the first draw of `default_rng(seed)`) nearest to the kept genome in full-genome L2. This is a **proxy, not ancestry**: the kept genome need not descend from that member, and crossover mixes many parents. Movement figures for the EA are descriptive and are labelled as a proxy everywhere.

## Hypotheses (written before running)

Each is reported held or not held. Success means kept validation accuracy >= 0.99. "Median" is the average of the 10th and 11th sorted values of 20.

| # | Hypothesis | Informed by |
| --- | --- | --- |
| D-H1 | `bp_step` succeeds in fewer than 20 of 20 runs, while tanh backpropagation succeeds in 20 of 20 on the same seeds (Part B) | The proposal; Part B |
| D-H2 | `bp_frozen` has a higher median kept validation accuracy than `bp_step` | The proposal's D2 |
| D-H3 | In `ea_step`, all four weight groups differ from the nearest initial member in all 20 seeds (proxy), and `ea_step` has a higher median kept validation accuracy than `bp_step` | The proposal |
| D-H4 (bonus, exploratory) | In `bp_ste`, `Wih` and `bh` change in all 20 seeds, and `bp_ste` has a higher median kept validation accuracy than `bp_step` | The proposal |

No hypothesis is added or changed after seeing results.

## Statistics

- Success rates with exact (Clopper-Pearson) 95% intervals.
- ERT (failures charged their full spend) with a bootstrap 95% interval: 10,000 resamples, `default_rng(100)`, rank-based percentiles as in Part B. ERT is not defined when no run succeeds, and is then reported as such.
- Median, minimum and maximum kept validation accuracy; stop reasons; the movement table.
- No other tests. Every table and figure states seeds 0-19 and n = 20.
- The decision-region figure shows seed 0 of each method.

## Plumbing pilot

Seeds 100-104 (tuning seeds), 5 runs for each of the four configurations, logged in `results/part_d_pilot.csv`, not part of any official result. Reported: stop reason, cost, steps, best validation accuracy, `hidden_unchanged`, microseconds per cost unit, file size and projected size of the 80 official runs, the movement summary, and whether one rerun per configuration reproduces history and weights. It changes no setting; it checks the plumbing and the properties only.

## Test-set rule

The test set is used once, by `part_d_test.py`, on the 20 kept networks of each of the four configurations (200 points), and only after:

1. all official runs, the statistics, the movement tables, the checks and the figures are committed, and
2. the owner approves.

The script refuses to run if its outputs exist, if outputs it depends on are missing, or (with Git) if anything is uncommitted. No setting, seed or selection changes whatever the numbers are. The tanh reference runs are not evaluated again; Part B's saved per-seed test accuracies are only quoted.

## Outputs

| Script | Output |
| --- | --- |
| `part_d.py pilot`, `part_d.py main` | `results/part_d_pilot*`, `results/part_d.csv`, `results/part_d/` |
| `part_d_checks.py` | `results/part_d_checks.txt` |
| `part_d_movement.py` | `results/part_d_movement.csv`, `part_d_movement_summary.csv` |
| `part_d_stats.py` | `results/part_d_summary.csv`, `part_d_report.txt` |
| `part_d_figures.py` | `figures/part_d_ecdf`, `part_d_movement`, `part_d_boundaries` (PDF and PNG) |
| `part_d_test.py` | `results/part_d_test.csv`, `part_d_test_summary.csv`, `part_d_test_report.txt` |

## Limitations

- Validation accuracy is used to stop, to select and to define success.
- The settings were tuned on tanh 2-4-2 and are used unchanged on step networks; the EA is not tuned for step networks.
- Only the hidden activation changes, so differences combine the loss of gradient information and the loss of smooth features; `bp_frozen` separates part of this.
- The EA movement is a proxy. The straight-through estimator is a biased gradient and is unclipped.
- Twenty seeds give wide intervals.

## Commands

Run from the project folder after committing. Reproduction in another folder uses `NEECAI_OUTPUT` and `NEECAI_SOURCE`, as in `README.md`.

```
python experiments/part_d.py selftest
python experiments/part_d_checks.py selftest
python experiments/part_d_movement.py selftest
python experiments/part_d_stats.py selftest
python experiments/part_d_figures.py selftest --out <folder outside the repository>
python experiments/part_d_test.py selftest
python experiments/part_d.py pilot
python experiments/part_d.py main
python experiments/part_d_checks.py
python experiments/part_d_movement.py
python experiments/part_d_stats.py
python experiments/part_d_figures.py
python experiments/part_d_test.py
```

## Addendum, 2026-12-08: pilot outcome and project rule

The plumbing pilot ran before any official run (20 runs, tuning seeds 100-104, Part B settings; `results/part_d_pilot_report.txt`). It changes no setting, seed, definition or hypothesis.

- 20 runs, 0 errors. Reruns of seed 100 of each configuration were identical in history and weights.
- P1 and P2 held in the pilot: `Wih` and `bh` exactly unchanged in 5 of 5 runs of `bp_step` and of `bp_frozen`; `Who` and `bo` changed in all of them.
- Projected size of the 80 official runs with full histories: 10.9 MB, so all histories are saved in full.
- Pilot stops: `bp_step` 5 patience, `ea_step` 4 target and 1 patience, `bp_frozen` 4 patience and 1 budget, `bp_ste` 5 patience.
- The owner confirmed that the two step copies are the one exception to the rule "never change forward", and `CLAUDE.md` now says so. The originals stay byte-identical.

## Addendum, 2026-12-08: straight-through learning-rate tuning (bonus)

Added after the pilot and before any official run, at the owner's request. It changes no hypothesis, no other setting and no seed of the official runs.

- **What is tuned:** only the learning rate of the straight-through estimator (`bp_ste`), over 0.03, 0.1 and 0.3 (0.3 is the default), 10 runs each on tuning seeds 100-109 (30 runs), all other settings as in Part B. Only training and validation data are used.
- **Selection rule, fixed in advance:** the highest median best validation accuracy (average of the 5th and 6th sorted values of 10, rounded to 10 decimals so float noise cannot break a tie); ties go to the lower learning rate.
- **Logging:** every tuning run is logged in `results/part_d_ste_tuning.csv` with its settings, runs in `results/part_d_ste_tuning/`, the summary and selection in `results/part_d_ste_tuning_summary.csv`, and the text in `results/part_d_ste_tuning_report.txt`. The runs at learning rate 0.3 on seeds 100-104 repeat the pilot's `bp_ste` runs and are logged separately.
- **Official use:** a new configuration `bp_ste_tuned` (same variant, the selected learning rate) runs on seeds 0-19 together with the default `bp_ste`. Both are reported, labelled bonus. If the selected rate is 0.3 the two are identical and this is stated. `part_d.py main` refuses to run until the tuning summary exists.
- **Hypotheses:** D-H4 stays as written and refers to the default `bp_ste` only. The tuned row is descriptive.
- **Caveat:** the straight-through estimator is the only method tuned for the step network; step backpropagation, the frozen control and the EA keep the Part B settings. The tuned row is therefore a bonus, not part of the fair comparison.

Commands, run before `part_d.py main`:

```
python experiments/part_d_ste_tuning.py selftest
python experiments/part_d_ste_tuning.py
```

## Addendum, 2026-12-08: after the official runs

The 100 official runs (20 seeds, 0-19, for each of `bp_step`, `ea_step`, `bp_frozen`, `bp_ste` and `bp_ste_tuned`) finished with 0 errors before any analysis was run, at commit 3e9eec9.

- The tuning selected learning rate 0.3 (`results/part_d_ste_tuning_report.txt`), the default, so `bp_ste_tuned` repeats `bp_ste`. A run-by-run comparison found no difference in any logged field, history or weight in all 20 seeds.
- At the owner's instruction the two rows are treated as one set of runs: the analysis scripts report a single straight-through row, and `part_d.py` (`require_identical_ste`) refuses to analyse if the two ever differ or if the tuned rate is not the default. The scripts' lists of reported configurations were changed for this; no hypothesis, rule, setting, seed, definition or statistic was changed.

## Addendum, 2026-12-08: files moved

The repository was reorganised after the results were final. This file moved from `experiments/part_d_protocol.md` to `docs/protocols/part_d.md`. Scripts, results and figures moved into per-part folders, and commands now use `python -m experiments.<part>.<script>` from the project folder. The text above is unchanged, so the paths in it are the paths at the time of writing. Old and new paths are listed in `docs/migration_map.md`. No setting, seed, rule or result changed.

Addendum (2026-12-08, documentation moved again): after this, `docs/migration_map.md` moved to `docs/archive/migration_map.md`, and `docs/starter/` to `docs/assignment/starter/`. The text above is unchanged. See `docs/archive/migration_map.md`.
