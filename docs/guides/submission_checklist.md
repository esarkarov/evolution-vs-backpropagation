# Submission checklist

Nothing below is done yet. Tick a box only after doing the step and checking the result. Stage 8 of [planning/implementation_plan.md](../planning/implementation_plan.md) lists the same steps in short.

## Deadlines

- [ ] Team target: submit on December 14, 2026.
- [ ] Moodle deadline: December 15, 2026.
- [ ] Demo and video: required. Due date and delivery route are still to be confirmed.

## Contents of the zip

- [ ] Part A files: `project_mlp.py`, `project_ea.py`, `check_solution.py`, `moons_splits.npz`. They use `HIDn = 4` and `python check_solution.py` ends with `All checks passed.`
- [ ] Part D copies: `project_mlp_step.py` and `project_ea_step.py`.
- [ ] `requirements.txt`.
- [ ] `experiments/` with every script that produces a reported number or figure.
- [ ] `results/`.
- [ ] `figures/`.
- [ ] `docs/`, including [protocols/](../protocols), [traceability.md](../reference/traceability.md) and [reproducing.md](reproducing.md).
- [ ] `README.md`.
- [ ] Report PDF, at most 6 pages plus appendix.
- [ ] Demo files, if we decide to include them.
- [ ] The zip has no `.venv`, no `__pycache__` and no `.git` folder.

## Clean-clone check

- [ ] Clone the repository into a new, empty folder.
- [ ] Create a virtual environment and run `pip install -r requirements.txt`.
- [ ] Run `python check_solution.py` and confirm `All checks passed.`
- [ ] Run one self-test, for example `python -m experiments.part_b.stats selftest`, and confirm it passes.

## Test from the extracted zip

- [ ] Extract the zip into a new folder with no `.git` folder.
- [ ] Create a virtual environment and run `pip install -r requirements.txt`.
- [ ] Run `python check_solution.py` and one self-test as above.
- [ ] Confirm that the scripts run without Git (see [reproducing.md](reproducing.md), "Git is not required").

## Report and numbers

- [ ] Every table and figure states its number of seeds.
- [ ] Every number in the report is in [results.md](../reference/results.md) and traces to a file ([traceability.md](../reference/traceability.md)).
- [ ] Limitations are stated, including that validation accuracy is used for stopping, selection and success.

## Upload

- [ ] Upload to Moodle and confirm the upload.
