# Demo

How to install, run and read the Streamlit demo recorded for the video. Live runs are demonstrations: nothing they produce is saved, and nothing is written into `results/` or `figures/`.

## Install and run

From the project folder, with the virtual environment active (Windows Command Prompt):

```bat
.venv\Scripts\activate.bat
pip install -r requirements.txt
streamlit run app/app.py --browser.gatherUsageStats false
```

Add `--server.headless true` to skip opening a browser. Run from the project folder, where `.streamlit/config.toml` sets the theme.

## Tabs

| Tab | What it shows |
| --- | --- |
| Overview | The question, three headline numbers (Part B cost ratio, Part C single-run backpropagation against the EA with population 1000, Part D step EA) and the settings of both methods. |
| Live comparison | One button runs backpropagation and the EA on the same seed: cost, validation accuracy, success, wall time, the accuracy curve against cost and both decision boundaries. |
| Part B | Success, ERT with interval, median cost and test accuracy in one table; the cost distribution. |
| Part C (2-2-2) | Buttons for the solved seed (13) and the stuck seed (0), a seed box, the saved stuck-run numbers, the results table, two figures. Verdicts are in an expander. |
| Part D (step neurons) | Why backpropagation cannot change the hidden layer, the results table, the weight-movement chart and a live step-EA panel (succeeding seed 0, failing seed 1). |

Every number is read from saved files under `results/`; a missing file gives a message naming it. Number-to-script map: [traceability.md](../reference/traceability.md).

## How live runs work

- Live runs use the tuned defaults of the frozen modules (backpropagation B06, EA E04) and the chosen seed; Part C uses a 2-2-2 network and Part D uses `project_ea_step.py`. The same seed gives the same cost as the saved run.
- Each run starts in a fresh worker process (`app/core/worker.py`) with a timeout of 60 s (Part B), 180 s (Part C) or 120 s (Part D); on timeout the worker is stopped and a message is shown.
- The worker gets a temporary copy of the data with empty test arrays, so the test split is never loaded. Test accuracies come from `part_b_test_summary.csv` and `part_d_test_summary.csv`.

## Expected live-run times (measured 2026-12-08, with worker start-up)

| Live run | Seed | Time |
| --- | --- | --- |
| Live comparison, backpropagation | 0 | 0.2 s |
| Live comparison, EA | 0 | 0.5 s |
| Part C backpropagation, solved seed | 13 | 0.7 s |
| Part C backpropagation, stuck seed | 0 | 15.5 s |
| Part D step EA, succeeding seed | 0 | 0.4 s |
| Part D step EA, failing seed | 1 | 4.8 s |

## Smoke test

```bat
python -m unittest discover -s app/tests -t . -p test_smoke.py
```
