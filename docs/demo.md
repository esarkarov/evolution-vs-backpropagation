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

The app opens in the browser. To run without opening a browser, add `--server.headless true`. Start it from the project folder: `.streamlit/config.toml` there sets the light theme and the minimal toolbar for recording.

## Layout

The page is wide and light, and every tab is meant to fit one screen at 1080p. Each tab has one or two sentences of introduction, short captions and an expander labelled "Details" for anything longer. Figures have a fixed size (700 px wide for the main figures, 600 px when two sit side by side, 330 px for decision boundaries); the "Larger view" expander under a figure shows the saved figure from the experiment scripts at 900 px.

| Tab | What it shows |
| --- | --- |
| Overview | The question, three headline numbers (Part B cost ratio, Part C success of single-run backpropagation against the EA with population 1000, Part D success of the step EA) and the settings table of both methods. |
| Live comparison | Seed box and one button that runs backpropagation and the EA on the same seed. Shows cost, validation accuracy, success and wall time of each method, one sentence comparing them, the validation-accuracy curve against cost (log axis) and the two decision boundaries side by side. |
| Part B | Success, expected running time with interval, median cost and test accuracy in one table; the cost distribution. Statistics and timing are under "Details". |
| Part C (2-2-2) | Buttons "Run solved seed (13)" and "Run stuck seed (0)", a seed box, the live result, the saved stuck-run numbers, the main results table, and two figures: cost distribution and stuck run against solved run. Hypothesis verdicts are in an expander. |
| Part D (step neurons) | Why backpropagation cannot change the hidden layer, the results table, the weight-movement chart and a live step-EA panel with buttons for a succeeding seed (0) and a failing seed (1). Gradient checks are under "Details". |

Every number on the tabs is read from the saved files under `results/` (and `moons_splits.npz` for the train and validation points only); if a file is missing, the tab shows a message naming it. The mapping of each reported number to its script and file is in [traceability.md](traceability.md).

The cost distribution, weight-movement and stuck-run curve charts are drawn by the app from the saved results; the official figures are the files in `figures/`, made by the experiment scripts, and are shown under "Larger view".

## How live runs work

- A live run uses the tuned defaults of the frozen project modules (backpropagation B06, EA E04) and the seed chosen in the app. Part C uses the same backpropagation defaults on a 2-2-2 network; Part D uses `project_ea_step.py`.
- Each run starts in a fresh worker process (`app/worker.py`) with a timeout (60 s for Part B, 180 s for Part C, 120 s for Part D). If the timeout is reached the worker is stopped and the app shows a message.
- The worker works on a temporary copy of the data that holds the train and validation splits and empty test arrays, so the test split is never loaded. Test accuracy on the result tabs comes from the saved files `part_b_test_summary.csv` and `part_d_test_summary.csv`.
- With the same seed, a live run gives the same cost as the saved run. The tabs show the saved cost beside the live one.

## Expected live-run times

Measured on this computer on 2026-12-08, including starting the worker process (one run each, one thread). The app shows the same waits next to the buttons.

| Live run | Seed | Time |
| --- | --- | --- |
| Live comparison, backpropagation | 0 | 0.2 s |
| Live comparison, EA | 0 | 0.5 s |
| Part C backpropagation, solved seed | 13 | 0.7 s |
| Part C backpropagation, stuck seed | 0 | 15.5 s |
| Part D step EA, succeeding seed | 0 | 0.4 s |
| Part D step EA, failing seed | 1 | 4.8 s |

Runs that fail go on until the patience limit, so they take longer. While a run is in progress all run buttons are disabled and a message is shown; a run that does not finish within its timeout is stopped and the app shows a short message. Times depend on the computer and its load.

## Smoke test

```bat
python -m unittest discover -s app -p test_smoke.py
```

It loads every tab without errors, runs the live comparison and the Part C and Part D presets, checks that buttons are disabled while a run is in progress, that a timeout gives a short message and no traceback, that the worker sees no test rows, that the app code does not name the test split, that a missing file gives a message, that every figure is at most 6.5 x 3.8 inches and no taller than 420 px on screen, and that `results/` and `figures/` are unchanged.
