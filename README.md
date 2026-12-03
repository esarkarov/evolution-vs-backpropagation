# Evolution vs Backpropagation

Final project for the course *Neuro-Evolution and Evolutionary Computation for AI*.

We train the same small 2-H-2 tanh network on `make_moons` in two ways, with backpropagation and with an evolutionary algorithm (EA), and compare which reaches a good network more cheaply and how reliably. Both methods are implemented from scratch in NumPy.

## Status

| Part | Content | Status |
| --- | --- | --- |
| A | Implementation of both methods (2-4-2) | Done, frozen at tag `part-a-frozen` |
| Tuning | Settings search on seeds 100+ | Done |
| B | Fair comparison, 30 seeds per method | Experiments done; report section not written |
| C | Harder 2-2-2 network | Not run yet |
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

## Regenerating Part B

Windows (Command Prompt), from the repository root, with the virtual environment active. The results here were made with Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2.

The scripts need a Git clone that contains the tag `part-a-frozen`. They refuse to run if the project files or data differ from that tag, or if `experiments/` or those files have uncommitted changes.

Self-tests on made-up data:

```bat
python experiments\stats.py selftest
python experiments\timing.py selftest
python experiments\figures.py selftest --out "%TEMP%\part_b_figures"
python experiments\test_eval.py selftest
```

Rebuild the statistics, timing summary and figures from the saved runs, without training. This overwrites the files:

```bat
python experiments\stats.py
python experiments\timing.py report
python experiments\figures.py
```

Full rerun from nothing. Use a separate clone, because the first two commands delete the saved runs and logs. `part_b.py` and `timing.py` skip work that is already logged.

```bat
del results\part_b.csv results\part_b_timing.csv
rmdir /s /q results\part_b
python experiments\part_b.py
python experiments\stats.py
python experiments\timing.py
python experiments\figures.py
```

**Timing depends on the machine and its load**, so wall times and the accepted rounds will differ. Run it on an idle, plugged-in computer. If interrupted, run `python experiments\timing.py` again.

Test set, last. **`test_eval.py` refuses to run if any of its three output files exists.** It also refuses if anything is uncommitted or an earlier output is missing. To reproduce the numbers in the separate clone:

```bat
del results\part_b_test.csv results\part_b_test_summary.csv results\part_b_test_report.txt
git add -A results figures
git commit -m "Regenerate Part B"
python experiments\test_eval.py
```

A reproduction must not lead to any change of setting, seed or selection.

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
