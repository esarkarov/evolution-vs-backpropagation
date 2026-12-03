# Evolution vs Backpropagation

Final project for the course *Neuro-Evolution and Evolutionary Computation for AI*.

We train the same small 2-H-2 tanh network on `make_moons` in two ways, with backpropagation and with an evolutionary algorithm (EA), and compare which reaches a good network more cheaply and how reliably. Both methods are implemented from scratch in NumPy.

## Status

| Part | Content | Status |
| --- | --- | --- |
| A | Implementation of both methods (2-4-2) | Done, frozen at tag `part-a-frozen` |
| Tuning | Settings search on seeds 100+ | Done |
| B | Fair comparison, 30 seeds per method | Not run yet |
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

## Repository layout

| Path | Content |
| --- | --- |
| `project_mlp.py` | Backpropagation: `gradients()`, `train()` |
| `project_ea.py` | EA: `run_ea()` and its operators |
| `check_solution.py` | Provided self-check |
| `moons_splits.npz` | Provided data: 600 train, 200 validation, 200 test |
| `experiments/` | Protocols and experiment scripts |
| `results/` | Run logs, summaries and saved runs |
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
