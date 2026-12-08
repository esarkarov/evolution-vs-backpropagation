# Part B protocol

Written 2026-12-04, after tuning and before any Part B run. Baseline: tag `part-a-frozen` (commit `058b94e`).

## Question and hypothesis

On the 2-4-2 network, which method reaches validation accuracy >= 0.99 more cheaply, and how reliably?

**Hypothesis:** backpropagation reaches the target more cheaply than the EA. This was informed by the tuning results (seeds 110-139: ERT 19.0 for backpropagation and 4,115.2 for the EA). It is reported as supported if the two-sided Mann-Whitney test gives p < 0.05 and A12 > 0.5.

## Runs

| Item | Value |
| --- | --- |
| Methods | `train(seed)` and `run_ea(seed)`, called with no settings |
| Seeds | 0-29, 30 runs per method |
| Network | 2-4-2 |
| Backpropagation defaults | batch 16, learning rate 0.3, momentum 0.9 |
| EA defaults | population 30, 2 elites, tournament 5, BLX-0.5 with probability 0.7, initial scale 1, start step 0.3, minimum step 0.01 |
| Stopping, both | target 0.99; budget 150,000 cost units; patience 30,000; `min_delta` 1e-4 |
| Cost | 1 per training-set `fitness` call, 3 per backpropagation epoch |
| Execution | one run at a time, numerical library threads set to 1 |

- The scripts refuse to run if `project_mlp.py`, `project_ea.py`, `check_solution.py` or `moons_splits.npz` differ from `part-a-frozen`, or if `experiments/` or those files have uncommitted changes.
- No setting changes after seeds 0-29 have been seen.
- A start entry is logged before each run, so a run killed from outside leaves a trace. A run that raises an error is logged and rerun on the same seed; no seed is replaced. A rerun of the script skips seeds that already completed.
- Seed 0 stays in the sample although `check_solution.py` has already run both methods on it and printed validation accuracy (0.990 for both, most recently on 2026-12-04, before this protocol was written).
- Every run saves its history, kept weights, settings, Python and NumPy versions and git commit.

## Definitions

- **Success:** validation accuracy >= 0.99. **Cost to target:** column 0 of the history at the first row where column 2 reaches it. A run that never reaches it has infinite cost.
- **Success rate:** successes divided by 30.
- **ERT:** cost to target of successful runs plus all cost spent by failed runs, divided by the number of successes. No successes means infinite ERT.
- **Median and interquartile range:** of the 30 costs to target, failures included as infinite. With the values sorted, the median is the average of values 15 and 16, and the quartiles are values 8 and 23. Infinite values are shown as "not reached".

## Statistics

- Mann-Whitney U on the 30 costs to target of each method, backpropagation first: `scipy.stats.mannwhitneyu` with `alternative="two-sided"`, `method="asymptotic"`, `use_continuity=True`.
- Cross-check against the code in the assignment appendix. That code can return p > 1 when U is within 0.5 of 450, while SciPy caps p at 1, so SciPy's p is compared with `min(p, 1)`.
- **A12:** probability that a random backpropagation run is cheaper than a random EA run, ties counting half. Checked against 1 - U/900. Effect size by the Lecture 5 thresholds 0.56, 0.64 and 0.71 (and 0.44, 0.36, 0.29).
- **Headline:** EA ERT divided by backpropagation ERT, with both success rates and a bootstrap 95% interval. **Secondary:** ratio of the median costs to target.
- **Bootstrap:** 10,000 resamples of the 30 runs with `default_rng(100)`, each method resampled independently, rank-based percentiles (sorted values 250 and 9,750). Intervals are reported for each ERT and for the ratio.
- If a method has no successes, its ERT is "not reached" and the ratio is not computed. If a resample of the ratio has no success in either method, the ratio interval is not reported.
- If every run fails, only success rates are reported. If all 60 costs are equal, the test is not defined.

## Figures

- ECDF of cost to target, both methods on one plot, divided by all 30 runs, logarithmic cost axis.
- **Secondary** ECDFs for targets 0.95 and 0.97, from the same runs, labelled secondary. They are not part of the official comparison.
- Decision boundary of one network per method: among the successful runs, the one at the lower median cost to target (ties: lowest seed). If a method has no successes: the run at the lower median best validation accuracy (ties: lowest seed), labelled as unsuccessful. The plots show train and validation points and three regions: class 0, class 1 and neither, because `accuracy` requires both output signs to be correct.
- Every figure and table states the number of seeds.

## Wall-clock time (secondary)

- One process, one numerical library thread. Only the `train` or `run_ea` call is timed.
- At the start of each session, one warm-up run per method on seed 999, logged and excluded.
- 5 rounds over seeds 0-29. For each seed both methods run back to back; which goes first alternates by seed and flips every round.
- A fixed benchmark (6,000 `fitness` calls on one genome drawn with `default_rng(999)`, about 1 s) runs before and after each round.
- A round is rejected if either of its benchmarks exceeds 1.2 times the best benchmark so far, rechecked after every round. Timing stops at 5 accepted rounds or 10 completed rounds. If fewer than 5 are accepted, the 5 completed rounds whose slower benchmark is lowest are used and the report says the condition was not met.
- An interrupted round is logged as discarded and redone. It does not count towards the 10 completed rounds.
- Each timed history must equal the main run's history, or timing stops.
- Reported: for each seed the median over the 5 rounds used; per method the median and interquartile range over the 30 seeds (same rank rule as above), the total, and the time per cost unit.
- All runs are logged, including warm-ups and discarded ones.

## Test set

Used once, after everything else is committed and after the owner approves. Reported: test accuracy of all 30 kept networks per method, median (average of sorted values 15 and 16) and minimum. `test_eval.py` refuses to run if its output exists, if anything is uncommitted or if earlier outputs are missing. Before that, its logic is checked only on made-up arrays. All other scripts remove the test arrays from the project modules.

## Notes

- The EA's minimum cost is 30 units, the initial population.
- Backpropagation checks validation every 3 cost units; the EA every 28 after its first population.
- Cost counts training passes as the assignment defines them. Wall-clock time also includes uncounted work, such as validation checks and, for backpropagation, the training RMSE computed after each epoch.
- Validation accuracy is used both to stop and select, and to define success.
- The settings come from the tuning on seeds 100-139, whose limitations (winners at range edges, 18 of 324 EA combinations, close runners-up) apply to this comparison.

## Commands

Run from the repository root, after committing the scripts.

```
python experiments/stats.py selftest
python experiments/timing.py selftest
python experiments/figures.py selftest --out <folder outside the repository>
python experiments/test_eval.py selftest
python experiments/part_b.py
python experiments/stats.py
python experiments/timing.py
python experiments/figures.py
python experiments/test_eval.py
```

| Script | Output |
| --- | --- |
| `part_b.py` | `results/part_b.csv`, `results/part_b/` |
| `stats.py` | `results/part_b_summary.csv`, `results/part_b_comparison.csv`, `results/part_b_report.txt` |
| `timing.py` | `results/part_b_timing*.csv`, `results/part_b_timing_report.txt` |
| `figures.py` | `figures/`, `results/part_b_boundary_runs.csv` |
| `test_eval.py` | `results/part_b_test*.csv`, `results/part_b_test_report.txt` |

## Addendum, 2026-12-04: running without Git and never overwriting results

Made **after** the Part B main runs, statistics, timing, figures and test-set evaluation. It changes how the scripts are checked and where they write. **It changes no setting, seed, statistic or result.** The text above is unchanged; where it differs from this addendum about running the scripts, this addendum applies.

The assignment asks for scripts that run as delivered, so they must work from a zip with no `.git` folder and no Git installed.

- **Frozen files.** `experiments/common.py` stores the SHA-256 hashes of `project_mlp.py`, `project_ea.py`, `check_solution.py` and `moons_splits.npz` as they are at `part-a-frozen`. In the `.py` files, CRLF line endings are converted to LF before hashing.
- **Without Git** (no `.git` folder, or Git not installed): the scripts, including `tune.py`, verify the four files against these hashes and log the commit as `unavailable`. The checks for uncommitted changes cannot be made, including the test script's check that everything is committed. Changes to `experiments/` are therefore not detected.
- **With Git:** the earlier checks are unchanged.
- **No overwriting.** A script that would write a result file that already exists refuses before writing. Run logs are only appended to, for runs not yet logged. A saved run file left behind without a log entry is renamed, not replaced.
- **Folders.** `NEECAI_OUTPUT` sets the folder that receives `results/` and `figures/` (default: the project folder). `NEECAI_SOURCE` sets the folder whose `results/` holds the saved runs and logs to read when rebuilding (default: the output folder).
- **Test set.** `test_eval.py` still refuses if its output exists in the output folder. Evaluating again in a separate folder is for reproducing the reported numbers only; nothing may be changed or selected in response.
- **Self-test.** `figures.py selftest` now writes into a new subfolder of the folder given with `--out`.

The commands to reproduce everything are in `README.md`.

## Addendum, 2026-12-08: files moved

The repository was reorganised after the results were final. This file moved from `experiments/part_b_protocol.md` to `docs/protocols/part_b.md`. Scripts, results and figures moved into per-part folders, and commands now use `python -m experiments.<part>.<script>` from the project folder. The text above is unchanged, so the paths in it are the paths at the time of writing. Old and new paths are listed in `docs/migration_map.md`. No setting, seed, rule or result changed.

Addendum (2026-12-08, documentation moved again): after this, `docs/migration_map.md` moved to `docs/archive/migration_map.md`, and `docs/starter/` to `docs/assignment/starter/`. The text above is unchanged. See `docs/archive/migration_map.md`.
