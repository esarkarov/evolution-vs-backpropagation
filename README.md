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
| D | Step neurons in the hidden layer | Not run yet |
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

Protocol: [experiments/tuning_protocol.md](experiments/tuning_protocol.md). Log of every run: [results/tuning.csv](results/tuning.csv).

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

Protocol: [experiments/part_b_protocol.md](experiments/part_b_protocol.md). Reports: [statistics](results/part_b_report.txt), [timing](results/part_b_timing_report.txt), [test set](results/part_b_test_report.txt). Figures: [figures/](figures/).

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

**Hypotheses** (written before the runs; `experiments/part_c_protocol.md`):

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

Protocol: [experiments/part_c_protocol.md](experiments/part_c_protocol.md). Reports: [statistics](results/part_c_report.txt), [stuck run](results/part_c_stuck_report.txt), [pilot](results/part_c_pilot_report.txt). Figures: `figures/part_c_*`.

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

### Self-tests on made-up data

```bat
python experiments\stats.py selftest
python experiments\timing.py selftest
python experiments\figures.py selftest --out "%TEMP%\part_b_figures"
python experiments\test_eval.py selftest
```

### Rebuild from the saved runs, without training

```bat
set "NEECAI_SOURCE=."
set "NEECAI_OUTPUT=..\neecai_rebuild"
python experiments\tune.py report
python experiments\stats.py
python experiments\timing.py report
python experiments\figures.py
python experiments\test_eval.py
set "NEECAI_SOURCE="
set "NEECAI_OUTPUT="
```

The last script evaluates the saved networks on the test set again, to reproduce the reported numbers. Leave it out if you do not need them.

### Rerun everything from nothing

```bat
set "NEECAI_SOURCE="
set "NEECAI_OUTPUT=..\neecai_rerun"
python experiments\tune.py 0
python experiments\tune.py 1
python experiments\tune.py 2
python experiments\tune.py repro
python experiments\tune.py freeze
python experiments\tune.py report
python experiments\part_b.py
python experiments\stats.py
python experiments\timing.py
python experiments\figures.py
python experiments\test_eval.py
set "NEECAI_OUTPUT="
```

- Run the commands one at a time and stop if one reports an error.
- `tune.py`, `part_b.py` and `timing.py` skip work already logged in the output folder, so an interrupted command can be run again.
- **Timing depends on the machine and its load**, so wall times and the accepted rounds will differ. Run it on an idle, plugged-in computer.
- **`test_eval.py` comes last and refuses to run if any of its three output files exists** in the output folder, or if an earlier output is missing there. With Git, it also refuses if anything is uncommitted.
- Reproducing must not lead to any change of setting, seed or selection.

### Rerun Part C

Part C runs in its own process, after the Part B steps. It reads only code and data, so it does not need Part B results. Use a new output folder.

```bat
set "NEECAI_SOURCE="
set "NEECAI_OUTPUT=..\neecai_rerun_c"
python experiments\part_c.py selftest
python experiments\part_c_stats.py selftest
python experiments\part_c_stuck.py selftest
python experiments\part_c_figures.py selftest --out ..\neecai_selftest_c
python experiments\part_c.py pilot
python experiments\part_c.py main
python experiments\part_c_stats.py
python experiments\part_c_stuck.py
python experiments\part_c_figures.py
set "NEECAI_OUTPUT="
```

- `part_c.py main` needs the finished pilot and its report, runs 6 workers in parallel and logs every run. Run it again to continue an interrupted run. The 420 runs take a long time, and about 32 MB of run files are written.
- Part C reports no wall time, so parallel runs are fine.

On macOS or Linux, use `/` in paths and `export NEECAI_OUTPUT=../neecai_rerun` (clear with `unset NEECAI_OUTPUT`).

## Repository layout

| Path | Content |
| --- | --- |
| `project_mlp.py` | Backpropagation: `gradients()`, `train()` |
| `project_ea.py` | EA: `run_ea()` and its operators |
| `check_solution.py` | Provided self-check |
| `moons_splits.npz` | Provided data: 600 train, 200 validation, 200 test |
| `experiments/` | Protocols and experiment scripts |
| `results/` | Run logs, summaries and saved runs |
| `figures/` | Figures made by the experiment scripts |
| `docs/` | Assignment PDF, proposal, implementation plan, original starter files |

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
