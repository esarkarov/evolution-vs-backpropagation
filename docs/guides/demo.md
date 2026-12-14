# Demo

How to install, run and read the Streamlit demo recorded for the video. Live runs are demonstrations: nothing they produce is saved, and nothing is written into `results/` or `figures/`.

## Install and run

From the project folder, with the virtual environment active (Windows Command Prompt):

```bat
.venv\Scripts\activate.bat
pip install -r requirements.txt
streamlit run app/app.py --browser.gatherUsageStats false
```

Add `--server.headless true` to skip opening a browser. Run from the project folder, where `.streamlit/config.toml` sets the accent colours and the menu.

The theme follows the system setting. To change it, open the menu at the top right and choose System, Light or Dark. Figures keep a white background in both themes.

## Hosted demo

https://evolution-vs-backpropagation-8k8f8kyxq8gulhtu7ctwqm.streamlit.app/

The hosted app is the same code, deployed from the `main` branch (main file `app/app.py`). Live runs on the hosted version can be slower than on a local computer, so the stuck Part C seed takes longer; cost values should match the saved results, and if a live cost ever differs slightly, the saved results in `results/` are the reference.

## Tabs

| Tab | What it shows |
| --- | --- |
| Overview | The question, three headline numbers (Part B cost ratio, Part C single-run backpropagation against the EA with population 1000, Part D step EA) and the methods table. Expanders hold the tuned settings and the script-to-file table ("Where do these numbers come from?"). |
| Live comparison | The saved costs and accuracy curves for a seed; one button repeats both methods live and adds both decision boundaries. Wall times are in the details. |
| Part B | Success, ERT with interval, median cost and test accuracy in one table; the cost distribution; the Mann-Whitney and A12 result in plain words. Wall times and the median-network boundaries are in the details. |
| Part C (2-2-2) | The results table, the saved stuck run, and a live panel: solved example (seed 13), stuck example (seed 0) or a chosen seed, with one Run button. Hypotheses, the loss-barrier note and the cost distribution are in the details. |
| Part D (step neurons) | Why backpropagation cannot change the hidden layer, the two main results, how far each weight group moves, and a live step-EA panel (succeeding example seed 0, failing example seed 1, or a chosen seed). Controls, the straight-through bonus, test accuracy and the gradient check are in the details. |
| Conclusion | When we would choose evolution over backpropagation and at what cost: one table with the measured results of Parts B, C and D, and four short statements. |

Hover over a figure and press Fullscreen to enlarge it to the whole window; press Esc to return.

Every result is read from saved files under `results/`, and the methods table from [methods.md](../reference/methods.md); a missing file gives a message naming it. Number-to-script map: [traceability.md](../reference/traceability.md).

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
