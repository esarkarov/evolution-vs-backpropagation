# Demo

A Streamlit app for the recorded video. It reads the saved results and figures and can run single networks live. Live runs are demonstrations and are not official results: nothing they produce is saved, and nothing is written into `results/` or `figures/`.

## Install

From the project folder, with the virtual environment active (Windows Command Prompt):

```bat
.venv\Scripts\activate.bat
pip install -r requirements-demo.txt
```

`requirements-demo.txt` adds Streamlit to `requirements.txt`. The experiments and `check_solution.py` do not need it.

## Run

From the project folder:

```bat
streamlit run app/app.py --browser.gatherUsageStats false
```

The app opens in the browser. To run without opening a browser, add `--server.headless true`.

## Tabs

| Tab | What it shows | Reads |
| --- | --- | --- |
| Overview | The question, the settings table of both methods, the cost definition, the tuned settings and where each result comes from | `docs/methods.md`, `results/tuning/tuning_summary.csv` |
| Live comparison | Backpropagation and the EA on 2-4-2 for a seed 0-29: validation accuracy against cost (log axis), the boundary of each kept network with train and validation points, cost, success, wall time, and the saved Part B run of the same seed | `moons_splits.npz` (train and validation only), `results/part_b/part_b.csv`, `part_b_comparison.csv` |
| Part B | Success, ERT with bootstrap intervals, cost distribution, test accuracy as saved, rough wall time | `results/part_b/`, `figures/part_b/` |
| Part C (2-2-2) | Main results table, ERT ratios, a live backpropagation run on 2-2-2 that shows whether it gets stuck, and the stuck-run numbers and figures | `results/part_c/`, `figures/part_c/` |
| Part D (step neurons) | Results table, why a step gives backpropagation zero gradient in the hidden layer, the measured movement table, and a live step-EA run | `results/part_d/`, `figures/part_d/` |

Every number on the result tabs is read from the saved files; if a file is missing, the tab shows a message naming it. The mapping of each reported number to its script and file is in [traceability.md](traceability.md).

## How live runs work

- A live run uses the tuned defaults of the frozen project modules (backpropagation B06, EA E04) and the seed chosen in the app. Part C uses the same backpropagation defaults on a 2-2-2 network; Part D uses `project_ea_step.py`.
- Each run starts in a fresh worker process (`app/worker.py`) with a timeout (60 s for Part B, 180 s for Part C, 120 s for Part D). If the timeout is reached the worker is stopped and the app shows a message.
- The worker works on a temporary copy of the data that holds the train and validation splits and empty test arrays, so the test split is never loaded. Test accuracy on the result tabs comes from the saved files `part_b_test_summary.csv` and `part_d_test_summary.csv`.
- With the same seed, a live run gives the same cost as the saved run. The tabs show the saved cost beside the live one.

## Expected live-run times

Measured on this computer on 2026-12-08, including starting the worker process (one run each, one thread):

| Live run | Seed | Time |
| --- | --- | --- |
| Part B backpropagation, 2-4-2 | 0 | 0.3 s |
| Part B EA, 2-4-2 | 0 and 5 | 0.5 s and 0.6 s |
| Part C backpropagation, 2-2-2, reaches the target | 13 | 0.7 s |
| Part C backpropagation, 2-2-2, gets stuck | 0 and 1 | 14.8 s and 13.8 s |
| Part D step EA, reaches the target | 0, 2 and 3 | 0.3 s to 0.5 s |
| Part D step EA, does not reach the target | 1 | 4.8 s |

Runs that fail go on until the patience limit, so they take longer. Times depend on the computer and its load.

## Smoke test

```bat
python -m unittest discover -s app -p test_smoke.py
```

It loads every tab without errors, runs the Part B live buttons, checks that the worker sees no test rows, that a timeout stops the worker, that the app code does not name the test split, that a missing file gives a message, and that `results/` and `figures/` are unchanged.
