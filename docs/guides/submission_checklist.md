# Submission checklist

Steps to do and verify before uploading the zip. Nothing below is done yet; tick a box only after doing the step and checking the result. Stage 8 of [implementation_plan.md](../planning/implementation_plan.md) lists the same steps in short.

## Deadlines

- [ ] Team target: December 14, 2026. Moodle deadline: December 15, 2026.
- [ ] Demo and video: required. Due date and delivery route are still to be confirmed.

## Contents of the zip

- [ ] Part A files: `project_mlp.py`, `project_ea.py`, `check_solution.py`, `moons_splits.npz` (`HIDn = 4`).
- [ ] Part D copies: `project_mlp_step.py` and `project_ea_step.py`.
- [ ] `requirements.txt`, `README.md`, `experiments/`, `results/`, `figures/`.
- [ ] `docs/`, including [protocols/](../protocols/), [traceability.md](../reference/traceability.md) and [reproducing.md](reproducing.md).
- [ ] `report/` with the final PDF, at most 6 pages plus appendix ([report/README.md](../../report/README.md)).
- [ ] `app/`, if we decide to include the demo.
- [ ] No `.venv`, no `__pycache__`, no `.git` folder.

## Clean-clone and zip check

Do this once from a fresh clone and once from the extracted zip (no `.git` folder).

- [ ] Create a virtual environment and run `pip install -r requirements.txt`.
- [ ] `python check_solution.py` ends with `All checks passed.`
- [ ] One self-test passes, for example `python -m experiments.part_b.stats selftest`.
- [ ] From the zip: the scripts run without Git (see [reproducing.md](reproducing.md), "Git is not required").

## Report and numbers

- [ ] Every table and figure states its number of seeds.
- [ ] Every number in the report is in [results.md](../reference/results.md) and traces to a file ([traceability.md](../reference/traceability.md)).
- [ ] Limitations are stated, including that validation accuracy is used for stopping, selection and success.

## Upload

- [ ] Upload to Moodle and confirm the upload.
