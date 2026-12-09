# Documentation and repository index

## Where things are

| Path | Content |
| --- | --- |
| `README.md` | Front page: status, quick start, key results, rules, team. |
| `docs/index.md` | This map. |
| `docs/reference/methods.md` | Methods, cost, stopping rules, seed ranges, Part D step copies. |
| `docs/reference/results.md` | Tuning, Part B, C and D results, hypotheses, limitations, links to saved reports. |
| `docs/guides/reproducing.md` | Setup, self-tests, rebuild and rerun commands for every part. |
| `docs/reference/traceability.md` | Every number in `results.md` with the script that produces it and the file it is read from. |
| `docs/reference/decisions.md` | Dated log of design and protocol decisions, with links to where each is recorded. |
| `docs/reference/glossary.md` | Definitions of the terms used in the project. |
| `docs/guides/submission_checklist.md` | Unticked checklist for the zip, the clean-clone check and the deadlines. |
| `docs/guides/demo.md` | How to install and run the Streamlit demo, what each tab shows, and expected live-run times. |
| `docs/repository_layout.md` | Files and folders, and the conventions for `experiments/`, `results/` and `figures/`. |
| `docs/assignment/NEECAI_final_project.pdf` | The assignment. |
| `docs/assignment/starter/` | Original starter files. |
| `docs/planning/proposal.md` | Strategy and reasoning. |
| `docs/planning/implementation_plan.md` | Stages, checkboxes, status. |
| `docs/protocols/` | Protocols written before the runs, with dated addenda: `tuning.md`, `part_b.md`, `part_c.md`, `part_d.md`. |
| `docs/archive/migration_map.md` | Old and new path of every moved file, for both restructures. |
| `project_mlp.py`, `project_ea.py`, `check_solution.py`, `moons_splits.npz` | Frozen Part A files. Not changed. |
| `project_mlp_step.py`, `project_ea_step.py` | Part D copies with a step in the hidden layer. |
| `experiments/common.py` | Shared helpers for all experiment scripts. |
| `experiments/tuning/` | `run.py` (tuning driver). |
| `experiments/part_b/` | `run.py`, `stats.py`, `timing.py`, `figures.py`, `test_eval.py`. |
| `experiments/part_c/` | `run.py`, `stats.py`, `stuck_run.py`, `figures.py`. |
| `experiments/part_d/` | `run.py`, `stats.py`, `figures.py`, `checks.py`, `movement.py`, `variants.py`, `ste_tuning.py`, `test_eval.py`, `test_reference.py`. |
| `results/<part>/` | Logs, summaries and reports of one part. `runs/` holds the saved runs, `pilot/` the pilot, `ste_tuning/` the straight-through tuning (Part D). `<part>` is `tuning`, `part_b`, `part_c` or `part_d`. |
| `figures/<part>/` | Figures of one part (`part_b`, `part_c`, `part_d`). |

## Running a script

From the project folder, with the virtual environment active, use the module form:

```bat
python -m experiments.part_d.run selftest
```

`docs/guides/reproducing.md` lists every command in order.

## The test set

The test set is used once per part, after everything else is committed. This is a procedural rule for our own run: the scripts refuse to overwrite outputs in the output folder, and reproducing into a separate folder (`NEECAI_OUTPUT`) is allowed. Reproducing must not lead to any change of setting, seed or selection.
