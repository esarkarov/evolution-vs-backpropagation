# Evolution vs Backpropagation

Final project for the course *Neuro-Evolution and Evolutionary Computation for AI*.

We train the same small 2-H-2 tanh network on `make_moons` in two ways, with backpropagation and with an evolutionary algorithm (EA), and compare which reaches a good network more cheaply and how reliably. Both methods are implemented from scratch in NumPy.

## Status

| Part | Content | Status |
| --- | --- | --- |
| A | Implementation of both methods (2-4-2) | Done, frozen at tag `part-a-frozen` |
| Tuning | Settings search on seeds 100+ | Done |
| B | Fair comparison, 30 seeds per method | Experiments done; report section not written |
| C | Harder 2-2-2 network | Experiments done; report section not written |
| D | Step neurons in the hidden layer (2-4-2) | Experiments and test set done; report section not written |
| Report | PDF, at most 6 pages plus appendix | Not written yet |

Details and task owners: [docs/implementation_plan.md](docs/implementation_plan.md).

## Setup

Windows (Command Prompt):

```bat
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
python check_solution.py
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python check_solution.py
```

The checker should end with `All checks passed.`

## Quick run

```bash
python project_mlp.py
python project_ea.py
```

Each trains one network with seed 0 and prints train and validation accuracy.

## Methods

| | Backpropagation | Evolutionary algorithm |
| --- | --- | --- |
| Search | Mini-batch gradient descent with momentum | Generational, real-coded |
| Main settings | batch 16, learning rate 0.3, momentum 0.9 | population 30, tournament 5, BLX-0.5 with probability 0.7 |
| Variation | Shuffled mini-batches | Gaussian mutation with self-adaptive step size (start 0.3, floor 0.01) |
| Initialization | `init_params` | Normal(0, 1) per gene |
| Retention | Best network on validation | 2 elites; best genome on validation |

Both stop at validation accuracy ≥ 0.99, at 150,000 cost units, or after 30,000 units without progress.

**Cost** is counted in passes over the training set: one `fitness()` call is 1, one backprop epoch is 3.

## Tuning results

18 settings per method, with the final selection on seeds 110–139 by expected running time (ERT).

| Method | Winner | Successes | ERT (cost units) |
| --- | --- | --- | --- |
| Backpropagation | B06 | 30/30 | 19.0 |
| EA | E04 | 30/30 | 4,115 |

These are tuning results, **not** the official Part B comparison. Limitations:

- Both winners sit at edges of their search ranges.
- The EA search covered 18 of 324 combinations; the backprop grid was covered fully.
- Neither winner is clearly better than its runner-up.

Protocol: [docs/protocols/tuning.md](docs/protocols/tuning.md). Log of every run: [results/tuning/tuning.csv](results/tuning/tuning.csv).

## Part B results

Seeds 0–29, 30 runs per method, target validation accuracy ≥ 0.99.

| | Backpropagation | EA |
| --- | --- | --- |
| Success rate | 30/30 | 30/30 |
| ERT in cost units (bootstrap 95%) | 17.2 (15.0–19.5) | 6,262.8 (3,398.4–10,696.1) |
| Cost to target, median (interquartile range) | 16.5 (12–21) | 3,656 (1,962–5,574) |
| Test accuracy, median (200 test points) | 0.995 | 0.995 |
| Test accuracy, minimum (200 test points) | 0.985 | 0.985 |
| Wall time per run, median (secondary, see warning) | 16.2 ms | 744 ms |

Over 30 seeds per method, backpropagation reached the target 364 times more cheaply than the EA by ERT (bootstrap 95% interval 195–635), with success rates of 30/30 for both. Mann–Whitney p = 2.8e-11, A12 = 1.000.

The test set was evaluated once, on the 30 kept networks of each method.

**Timing warning:** only 1 of 10 timing rounds met the benchmark condition, so the protocol's fallback applies. Treat wall times as rough.

Limitations: validation accuracy is used both to stop and select and to define success, and the tuning limitations above carry over.

Protocol: [docs/protocols/part_b.md](docs/protocols/part_b.md). Reports: [statistics](results/part_b/part_b_report.txt), [timing](results/part_b/part_b_timing_report.txt), [test set](results/part_b/part_b_test_report.txt). Figures: [figures/](figures/).

## Part C results

2-2-2 network, Part B settings (tuned on 2-4-2, not retuned), target validation accuracy ≥ 0.99. Single runs and EA populations use seeds 0–29 (30 runs each); restarts use 30 groups of 10 runs on seeds 1000–1299. EA population 30 is the main EA run. Budget 150,000 and patience 30,000 for every run. No test set was used.

| Method | Success rate (exact 95%) | ERT in cost units (bootstrap 95%) |
| --- | --- | --- |
| Backpropagation, single run | 3/30 (0.02–0.27) | 306,708 (117,786 – not reached) |
| EA, population 30 | 6/30 (0.08–0.39) | 544,531 (255,549–1,894,874) |
| EA, population 200 | 7/30 (0.10–0.42) | 503,042 (244,238–1,357,046) |
| EA, population 1000 | 20/30 (0.47–0.83) | 162,278 (117,647–240,256) |
| Backpropagation, 10 restarts, all 10 run (primary) | 28/30 (0.78–0.99) | 306,529 (272,893–354,802) |
| Backpropagation, 10 restarts, stop at first success (secondary) | 28/30 (0.78–0.99) | 127,399 (79,213–186,484) |

ERT ratio, EA population 1000 over restarts with all 10 run: 0.53 (0.37–0.81); over restarts that stop at the first success: 1.27 (0.76–2.39). Population 200 over all-10 restarts: 1.64 (0.81–4.67).

**Hypotheses** (written before the runs; `docs/protocols/part_c.md`):

| # | Hypothesis | Verdict |
| --- | --- | --- |
| H1 | Single-run backpropagation succeeds in fewer than 30 of 30 runs | Held (3/30) |
| H2 | EA success rate at population 30 is at least backpropagation's | Held (6/30 against 3/30) |
| H3 | EA success rises with population while ERT does not fall monotonically | Not held (ERT fell from 544,531 to 503,042 to 162,278) |
| H4 | Restart groups succeed more often than single runs | Held (28/30 against 3/30) |
| H5 | Restarts (all 10 run) have a lower ERT than every EA population | Not held (population 1000: 162,278 against 306,529) |
| H6 | The stuck run's hidden boundaries are within 15° of parallel and every tested line has a barrier (exploratory) | Not held (39.4° apart; barrier on all 24 lines) |

**Stuck run:** backpropagation seed 0 (lower median kept validation accuracy among the 27 failed seeds of 0–29), kept validation accuracy 0.905. Training loss 0.357, gradient norm 0.032, both hidden units saturated (97–98% of points with |a| > 0.95), 3 negative Hessian eigenvalues, and a loss barrier on all 24 straight lines to eight equivalent versions of each of three solved networks (seeds 13, 17, 20). A barrier on a line does not prove that no downhill path exists.

Limitations: population 200 and 1000 often ended on the budget (20 and 9 of 30 runs), so their failures mean "not reached within about 757 or 150 generations"; validation accuracy is used to stop, select and define success; settings come from 2-4-2; the stuck-run analysis covers one run; population 30 is shared with the main EA runs.

Protocol: [docs/protocols/part_c.md](docs/protocols/part_c.md). Reports: [statistics](results/part_c/part_c_report.txt), [stuck run](results/part_c/part_c_stuck_report.txt), [pilot](results/part_c/pilot/part_c_pilot_report.txt). Figures: `figures/part_c/part_c_*`.

## Part D results

2-4-2 network with a step in the hidden layer (`step(z) = 1 if z > 0 else -1`), Part B settings (tuned on tanh, not retuned), 20 seeds (0–19) per method, target validation accuracy ≥ 0.99, budget 150,000, patience 30,000. Copies `project_mlp_step.py` and `project_ea_step.py` change only the hidden activation (and, in the backpropagation copy, use its true derivative, which is 0). The originals are unchanged.

| Method | Success rate (exact 95%) | ERT (bootstrap 95%) | Validation accuracy, median / min | Test accuracy, median / min (200 points) |
| --- | --- | --- | --- | --- |
| Backpropagation, step, true derivative | 0/20 (0.00–0.17) | not defined | 0.827 / 0.670 | 0.875 / 0.745 |
| EA, step | 13/20 (0.41–0.85) | 32,149 (12,952–71,401) | 0.990 / 0.895 | 0.995 / 0.915 |
| Backpropagation, tanh, hidden layer frozen (diagnostic) | 0/20 (0.00–0.17) | not defined | 0.923 / 0.885 | 0.955 / 0.910 |
| Backpropagation, step, straight-through (bonus) | 0/20 (0.00–0.17) | not defined | 0.865 / 0.855 | 0.888 / 0.875 |
| Reference: Part B backpropagation, tanh (not rerun) | 20/20 (0.83–1.00) | 17.4 (14.4–20.6) | 0.995 / 0.990 | 0.995 / 0.985 |
| Reference: Part B EA, tanh (not rerun) | 20/20 (0.83–1.00) | 3,694 (2,997–4,447) | 0.990 / 0.990 | 0.995 / 0.985 |

The test set was evaluated once, on the 20 kept networks per method, after all results were committed. The tanh reference rows quote Part B's saved test accuracies for seeds 0–19 (`results/part_d/part_d_test_reference.txt`); they were not evaluated again. In every row the kept network is the one with the best validation accuracy.

**Which weights change:** backpropagation with the true derivative changes only `Who` and `bo`; `Wih` and `bh` stay exactly at their initial values (verified in all 20 seeds, also for the frozen control). The EA can change all 22 weights. Median L2 movement from the start (seeds changed of 20; the EA start is the nearest member of the initial population, a proxy and not ancestry):

| Method | `Wih` | `bh` | `Who` | `bo` |
| --- | --- | --- | --- | --- |
| Backpropagation, step | 0 (0/20) | 0 (0/20) | 7.88 (20/20) | 1.91 (20/20) |
| EA, step (proxy) | 3.20 (20/20) | 2.31 (20/20) | 4.16 (20/20) | 1.02 (20/20) |
| Backpropagation, tanh, frozen | 0 (0/20) | 0 (0/20) | 170.9 (20/20) | 2.00 (20/20) |
| Backpropagation, step, straight-through | 97.2 (20/20) | 6.27 (20/20) | 6.72 (20/20) | 1.53 (20/20) |

**Finite-difference check:** the loss is piecewise constant in `Wih` and `bh`, so central differences there are 0 (0 of 12 parameters nonzero for seeds 0–4), which matches the zero gradient but carries no information. At a constructed threshold crossing the difference is 1.9e2, 1.9e4 and 1.9e6 for steps 1e-3, 1e-5 and 1e-7, growing as 1/step. The output-layer check (`Who`, `bo`) is valid, with a largest difference of 2.4e-10 (`results/part_d/part_d_checks.txt`).

**Hypotheses** (written before the runs; `docs/protocols/part_d.md`; seeds 0–19):

| # | Hypothesis | Verdict |
| --- | --- | --- |
| D-H1 | Step backpropagation succeeds in fewer than 20 of 20 runs, while Part B tanh backpropagation succeeds in 20 of 20 | Held (0/20 against 20/20) |
| D-H2 | The frozen-hidden tanh control has a higher median kept validation accuracy than step backpropagation | Held (0.923 against 0.827) |
| D-H3 | The step EA changes all four weight groups in all 20 seeds and has a higher median validation accuracy than step backpropagation | Held (20/20 in every group; 0.990 against 0.827) |
| D-H4 (bonus, exploratory) | Straight-through changes `Wih` and `bh` in all 20 seeds and has a higher median validation accuracy than step backpropagation | Held (20/20; 0.865 against 0.827) |

Verified properties, not hypotheses: step backpropagation and the frozen control leave `Wih` and `bh` exactly unchanged and change `Who` and `bo` in all 20 seeds.

**Straight-through learning rate (bonus):** tuned over 0.03, 0.1 and 0.3 on seeds 100–109 (highest median best validation accuracy, ties to the lower rate). It chose 0.3, the default, so the default and tuned runs on seeds 0–19 are identical in every run and count as one set.

Limitations: validation accuracy is used to stop, select and define success; the settings come from tanh 2-4-2 and were not retuned for step networks, so the comparison measures these settings, not each method's best case (only the straight-through learning rate was tuned, over three values); the EA movement is a proxy; 20 seeds give wide intervals (EA 13/20 has an exact interval of 0.41–0.85); the frozen control differs from step backpropagation in the hidden features (tanh against step) as well as in the output weights, so it isolates the effect of the nonlinearity only roughly; the test accuracy of the step EA on 200 points has a resolution of 0.005.

Protocol: [docs/protocols/part_d.md](docs/protocols/part_d.md). Reports: [statistics](results/part_d/part_d_report.txt), [gradient checks](results/part_d/part_d_checks.txt), [test set](results/part_d/part_d_test_report.txt), [tanh test reference](results/part_d/part_d_test_reference.txt), [straight-through tuning](results/part_d/ste_tuning/part_d_ste_tuning_report.txt). Figures: `figures/part_d/part_d_*`.

## Reproducing the results

Windows (Command Prompt), from the project folder, with the virtual environment active. The results here were made with Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2.

**Git is not required.** The scripts also run from a plain zip:

- Without a `.git` folder or without Git, they verify `project_mlp.py`, `project_ea.py`, `check_solution.py` and `moons_splits.npz` against the SHA-256 hashes of `part-a-frozen` (line endings of `.py` files normalized) and record the commit as `unavailable`. Changes to `experiments/` cannot be detected.
- With Git, they compare those files with the tag `part-a-frozen` and refuse to run if they or `experiments/` have uncommitted changes.

**Existing results are never overwritten.** Reproduce into a separate folder outside the project, using two environment variables:

| Variable | Meaning | Default |
| --- | --- | --- |
| `NEECAI_OUTPUT` | Folder that receives `results/` and `figures/` | the project folder |
| `NEECAI_SOURCE` | Folder whose `results/` holds saved runs and logs to read | the output folder |

Use a new or empty output folder each time. The variables stay set until you clear them or close the window.

The rule that the test set is used once is a procedural rule for our own run. The scripts refuse to overwrite outputs in the output folder, and reproducing into a separate folder is allowed.

### Self-tests on made-up data

```bat
python -m experiments.part_b.stats selftest
python -m experiments.part_b.timing selftest
python -m experiments.part_b.figures selftest --out "%TEMP%\part_b_figures"
python -m experiments.part_b.test_eval selftest
```

### Rebuild from the saved runs, without training

```bat
set "NEECAI_SOURCE=."
set "NEECAI_OUTPUT=..\neecai_rebuild"
python -m experiments.tuning.run report
python -m experiments.part_b.stats
python -m experiments.part_b.timing report
python -m experiments.part_b.figures
python -m experiments.part_b.test_eval
set "NEECAI_SOURCE="
set "NEECAI_OUTPUT="
```

The last script evaluates the saved networks on the test set again, to reproduce the reported numbers. Leave it out if you do not need them.

### Rerun everything from nothing

```bat
set "NEECAI_SOURCE="
set "NEECAI_OUTPUT=..\neecai_rerun"
python -m experiments.tuning.run 0
python -m experiments.tuning.run 1
python -m experiments.tuning.run 2
python -m experiments.tuning.run repro
python -m experiments.tuning.run freeze
python -m experiments.tuning.run report
python -m experiments.part_b.run
python -m experiments.part_b.stats
python -m experiments.part_b.timing
python -m experiments.part_b.figures
python -m experiments.part_b.test_eval
set "NEECAI_OUTPUT="
```

- Run the commands one at a time and stop if one reports an error.
- `experiments.tuning.run`, `experiments.part_b.run` and `experiments.part_b.timing` skip work already logged in the output folder, so an interrupted command can be run again.
- **Timing depends on the machine and its load**, so wall times and the accepted rounds will differ. Run it on an idle, plugged-in computer.
- **`experiments.part_b.test_eval` comes last and refuses to run if any of its three output files exists** in the output folder, or if an earlier output is missing there. With Git, it also refuses if anything is uncommitted.
- Reproducing must not lead to any change of setting, seed or selection.

### Rerun Part C

Part C runs in its own process, after the Part B steps. It reads only code and data, so it does not need Part B results. Use a new output folder.

```bat
set "NEECAI_SOURCE="
set "NEECAI_OUTPUT=..\neecai_rerun_c"
python -m experiments.part_c.run selftest
python -m experiments.part_c.stats selftest
python -m experiments.part_c.stuck_run selftest
python -m experiments.part_c.figures selftest --out ..\neecai_selftest_c
python -m experiments.part_c.run pilot
python -m experiments.part_c.run main
python -m experiments.part_c.stats
python -m experiments.part_c.stuck_run
python -m experiments.part_c.figures
set "NEECAI_OUTPUT="
```

- `experiments.part_c.run main` needs the finished pilot and its report, runs 6 workers in parallel and logs every run. Run it again to continue an interrupted run. The 420 runs take a long time, and about 32 MB of run files are written.
- Part C reports no wall time, so parallel runs are fine.

### Rerun Part D

Part D runs in its own process. It reads only code and data. The two copies `project_mlp_step.py` and `project_ea_step.py` are checked by SHA-256 and against the original files (tag `part-d-copies-frozen` with Git). Use a new output folder.

```bat
set "NEECAI_SOURCE="
set "NEECAI_OUTPUT=..\neecai_rerun_d"
python -m experiments.part_d.run selftest
python -m experiments.part_d.stats selftest
python -m experiments.part_d.movement selftest
python -m experiments.part_d.checks selftest
python -m experiments.part_d.figures selftest --out ..\neecai_selftest_d
python -m experiments.part_d.ste_tuning selftest
python -m experiments.part_d.test_eval selftest
python -m experiments.part_d.run pilot
python -m experiments.part_d.ste_tuning
python -m experiments.part_d.run main
python -m experiments.part_d.stats
python -m experiments.part_d.checks
python -m experiments.part_d.movement
python -m experiments.part_d.figures
python -m experiments.part_d.test_eval
python -m experiments.part_d.test_reference
set "NEECAI_OUTPUT="
```

- `experiments.part_d.run main` needs the finished pilot and the straight-through tuning summary, runs 6 workers in parallel and logs every run. Run it again to continue an interrupted run.
- `experiments.part_d.stats`, `experiments.part_d.checks`, `experiments.part_d.movement` and `experiments.part_d.figures` read the Part B runs for the tanh reference rows; set `NEECAI_SOURCE` to a folder holding them if the output folder does not.
- **`experiments.part_d.test_eval` comes last and refuses to run if its outputs exist**, if an earlier output is missing, or (with Git) if anything is uncommitted. It evaluates the test set once. `experiments.part_d.test_reference` only quotes Part B's saved test accuracies and needs `results/part_b/part_b_test.csv` in the source folder.
- Reproducing must not lead to any change of setting, seed or selection.

On macOS or Linux, use `/` in paths and `export NEECAI_OUTPUT=../neecai_rerun` (clear with `unset NEECAI_OUTPUT`).

## Repository layout

| Path | Content |
| --- | --- |
| `project_mlp.py` | Backpropagation: `gradients()`, `train()` |
| `project_ea.py` | EA: `run_ea()` and its operators |
| `project_mlp_step.py`, `project_ea_step.py` | Part D copies with a step in the hidden layer |
| `check_solution.py` | Provided self-check |
| `moons_splits.npz` | Provided data: 600 train, 200 validation, 200 test |
| `experiments/common.py` | Shared helpers |
| `experiments/tuning/`, `part_b/`, `part_c/`, `part_d/` | Experiment scripts, run as `python -m experiments.<part>.<script>` |
| `results/<part>/` | Logs, summaries and reports; `runs/` saved runs, `pilot/`, `ste_tuning/` (Part D) |
| `figures/<part>/` | Figures made by the experiment scripts |
| `docs/` | Assignment PDF, proposal, implementation plan, `index.md`, `migration_map.md`, `protocols/`, original starter files |

Every command runs from the project folder. See [docs/index.md](docs/index.md) for the full map and [docs/migration_map.md](docs/migration_map.md) for the old paths.

## Rules we follow

- NumPy only in the algorithms; SciPy for statistics, Matplotlib for figures.
- Shared functions, data loading and the dataset split are not changed.
- The test set is not used for training, tuning, stopping or model selection.
- All randomness comes from `np.random.default_rng(seed)`.
- Tuning uses seeds 100+; official runs use the seeds set by the assignment.
- Every reported number and figure comes from a script in this repository.

## Team

| Name | Responsibility |
| --- | --- |
| | |

This repository stays private during the course.
