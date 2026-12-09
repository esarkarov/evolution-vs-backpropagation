# Evolution vs Backpropagation

Final project for the course *Neuro-Evolution and Evolutionary Computation for AI*.

We train the same small 2-H-2 tanh network on `make_moons` in two ways, with backpropagation and with an evolutionary algorithm (EA), and compare which reaches a good network more cheaply and how reliably. Both methods are implemented from scratch in NumPy.

## Status

| Part | Content | Status |
| --- | --- | --- |
| A | Implementation of both methods (2-4-2) | Done, frozen at tag `part-a-frozen` |
| Tuning | Settings search on seeds 100+ | Done |
| B | Fair comparison, 30 seeds per method | Experiments done |
| C | Harder 2-2-2 network | Experiments done |
| D | Step neurons in the hidden layer (2-4-2) | Experiments done |
| Report | PDF, at most 6 pages plus appendix | In progress |
| Demo | Presentation of the project | Not started |

## Quick start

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

## Key results

| Part | Setting | Result |
| --- | --- | --- |
| B | Backpropagation, 30 seeds | 30/30 success, ERT 17.2 cost units |
| B | EA, 30 seeds | 30/30 success, ERT 6,262.8 cost units |
| C | Backpropagation, single run (2-2-2) | 3/30 success |
| C | EA, population 1000 (2-2-2) | 20/30 success |
| C | Backpropagation, 10 restarts, all 10 run (2-2-2) | 28/30 success |
| D | Backpropagation, step, true derivative | 0/20 success |
| D | EA, step | 13/20 success |

ERT is the expected running time in cost units. All tables, intervals, hypotheses and limitations: [docs/reference/results.md](docs/reference/results.md).

## Documentation

- [docs/index.md](docs/index.md): map of all documentation
- [docs/reference/methods.md](docs/reference/methods.md): methods, cost, stopping rules, seeds
- [docs/reference/results.md](docs/reference/results.md): all results
- [docs/guides/reproducing.md](docs/guides/reproducing.md): how to reproduce the results
- [docs/repository_layout.md](docs/repository_layout.md): files and folders
- [docs/reference/traceability.md](docs/reference/traceability.md): every reported number with its script and source file
- [docs/reference/decisions.md](docs/reference/decisions.md): dated log of design and protocol decisions
- [docs/reference/glossary.md](docs/reference/glossary.md): terms used in the project
- [docs/guides/submission_checklist.md](docs/guides/submission_checklist.md): steps before submitting
- [docs/guides/demo.md](docs/guides/demo.md): the Streamlit demo for the video
- [docs/protocols/](docs/protocols): protocols written before the runs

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
| to fill | to fill |

This repository stays private during the course.
