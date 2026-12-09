# Migration map

Generated from the Git history between the tag `before-restructure` and the restructured tree (`git diff -M --name-status`). Every move is a `git mv`; file contents of moved results and figures are unchanged. Scripts changed only in imports, path constants and message texts.

## Moved files

| Old path | New path |
| --- | --- |
| `experiments/figures.py` | `experiments/part_b/figures.py` |
| `experiments/part_b.py` | `experiments/part_b/run.py` |
| `experiments/part_b_protocol.md` | `docs/protocols/part_b.md` |
| `experiments/part_c.py` | `experiments/part_c/run.py` |
| `experiments/part_c_figures.py` | `experiments/part_c/figures.py` |
| `experiments/part_c_protocol.md` | `docs/protocols/part_c.md` |
| `experiments/part_c_stats.py` | `experiments/part_c/stats.py` |
| `experiments/part_c_stuck.py` | `experiments/part_c/stuck_run.py` |
| `experiments/part_d.py` | `experiments/part_d/run.py` |
| `experiments/part_d_checks.py` | `experiments/part_d/checks.py` |
| `experiments/part_d_figures.py` | `experiments/part_d/figures.py` |
| `experiments/part_d_movement.py` | `experiments/part_d/movement.py` |
| `experiments/part_d_protocol.md` | `docs/protocols/part_d.md` |
| `experiments/part_d_stats.py` | `experiments/part_d/stats.py` |
| `experiments/part_d_ste_tuning.py` | `experiments/part_d/ste_tuning.py` |
| `experiments/part_d_test.py` | `experiments/part_d/test_eval.py` |
| `experiments/part_d_test_reference.py` | `experiments/part_d/test_reference.py` |
| `experiments/part_d_variants.py` | `experiments/part_d/variants.py` |
| `experiments/stats.py` | `experiments/part_b/stats.py` |
| `experiments/test_eval.py` | `experiments/part_b/test_eval.py` |
| `experiments/timing.py` | `experiments/part_b/timing.py` |
| `experiments/tune.py` | `experiments/tuning/run.py` |
| `experiments/tuning_protocol.md` | `docs/protocols/tuning.md` |
| `figures/part_b_boundaries.pdf` | `figures/part_b/part_b_boundaries.pdf` |
| `figures/part_b_boundaries.png` | `figures/part_b/part_b_boundaries.png` |
| `figures/part_b_ecdf.pdf` | `figures/part_b/part_b_ecdf.pdf` |
| `figures/part_b_ecdf.png` | `figures/part_b/part_b_ecdf.png` |
| `figures/part_b_ecdf_secondary.pdf` | `figures/part_b/part_b_ecdf_secondary.pdf` |
| `figures/part_b_ecdf_secondary.png` | `figures/part_b/part_b_ecdf_secondary.png` |
| `figures/part_c_ecdf.pdf` | `figures/part_c/part_c_ecdf.pdf` |
| `figures/part_c_ecdf.png` | `figures/part_c/part_c_ecdf.png` |
| `figures/part_c_stuck_boundary.pdf` | `figures/part_c/part_c_stuck_boundary.pdf` |
| `figures/part_c_stuck_boundary.png` | `figures/part_c/part_c_stuck_boundary.png` |
| `figures/part_c_stuck_curve.pdf` | `figures/part_c/part_c_stuck_curve.pdf` |
| `figures/part_c_stuck_curve.png` | `figures/part_c/part_c_stuck_curve.png` |
| `figures/part_c_stuck_line.pdf` | `figures/part_c/part_c_stuck_line.pdf` |
| `figures/part_c_stuck_line.png` | `figures/part_c/part_c_stuck_line.png` |
| `figures/part_d_boundaries.pdf` | `figures/part_d/part_d_boundaries.pdf` |
| `figures/part_d_boundaries.png` | `figures/part_d/part_d_boundaries.png` |
| `figures/part_d_ecdf.pdf` | `figures/part_d/part_d_ecdf.pdf` |
| `figures/part_d_ecdf.png` | `figures/part_d/part_d_ecdf.png` |
| `figures/part_d_movement.pdf` | `figures/part_d/part_d_movement.pdf` |
| `figures/part_d_movement.png` | `figures/part_d/part_d_movement.png` |
| `results/part_b.csv` | `results/part_b/part_b.csv` |
| `results/part_b_boundary_runs.csv` | `results/part_b/part_b_boundary_runs.csv` |
| `results/part_b_comparison.csv` | `results/part_b/part_b_comparison.csv` |
| `results/part_b_report.txt` | `results/part_b/part_b_report.txt` |
| `results/part_b_summary.csv` | `results/part_b/part_b_summary.csv` |
| `results/part_b_test.csv` | `results/part_b/part_b_test.csv` |
| `results/part_b_test_report.txt` | `results/part_b/part_b_test_report.txt` |
| `results/part_b_test_summary.csv` | `results/part_b/part_b_test_summary.csv` |
| `results/part_b_timing.csv` | `results/part_b/part_b_timing.csv` |
| `results/part_b_timing_per_seed.csv` | `results/part_b/part_b_timing_per_seed.csv` |
| `results/part_b_timing_report.txt` | `results/part_b/part_b_timing_report.txt` |
| `results/part_b_timing_summary.csv` | `results/part_b/part_b_timing_summary.csv` |
| `results/part_c.csv` | `results/part_c/part_c.csv` |
| `results/part_c_comparison.csv` | `results/part_c/part_c_comparison.csv` |
| `results/part_c_failed_runs.csv` | `results/part_c/part_c_failed_runs.csv` |
| `results/part_c_groups.csv` | `results/part_c/part_c_groups.csv` |
| `results/part_c_pilot.csv` | `results/part_c/pilot/part_c_pilot.csv` |
| `results/part_c_pilot_report.txt` | `results/part_c/pilot/part_c_pilot_report.txt` |
| `results/part_c_report.txt` | `results/part_c/part_c_report.txt` |
| `results/part_c_stuck_hessian.csv` | `results/part_c/part_c_stuck_hessian.csv` |
| `results/part_c_stuck_line_curves.csv` | `results/part_c/part_c_stuck_line_curves.csv` |
| `results/part_c_stuck_lines.csv` | `results/part_c/part_c_stuck_lines.csv` |
| `results/part_c_stuck_report.txt` | `results/part_c/part_c_stuck_report.txt` |
| `results/part_c_stuck_summary.csv` | `results/part_c/part_c_stuck_summary.csv` |
| `results/part_c_summary.csv` | `results/part_c/part_c_summary.csv` |
| `results/part_d.csv` | `results/part_d/part_d.csv` |
| `results/part_d_checks.txt` | `results/part_d/part_d_checks.txt` |
| `results/part_d_movement.csv` | `results/part_d/part_d_movement.csv` |
| `results/part_d_movement_summary.csv` | `results/part_d/part_d_movement_summary.csv` |
| `results/part_d_pilot.csv` | `results/part_d/pilot/part_d_pilot.csv` |
| `results/part_d_pilot_report.txt` | `results/part_d/pilot/part_d_pilot_report.txt` |
| `results/part_d_report.txt` | `results/part_d/part_d_report.txt` |
| `results/part_d_ste_tuning.csv` | `results/part_d/ste_tuning/part_d_ste_tuning.csv` |
| `results/part_d_ste_tuning_report.txt` | `results/part_d/ste_tuning/part_d_ste_tuning_report.txt` |
| `results/part_d_ste_tuning_summary.csv` | `results/part_d/ste_tuning/part_d_ste_tuning_summary.csv` |
| `results/part_d_summary.csv` | `results/part_d/part_d_summary.csv` |
| `results/part_d_test.csv` | `results/part_d/part_d_test.csv` |
| `results/part_d_test_reference.txt` | `results/part_d/part_d_test_reference.txt` |
| `results/part_d_test_report.txt` | `results/part_d/part_d_test_report.txt` |
| `results/part_d_test_summary.csv` | `results/part_d/part_d_test_summary.csv` |
| `results/tuning.csv` | `results/tuning/tuning.csv` |
| `results/tuning_summary.csv` | `results/tuning/tuning_summary.csv` |

## Saved runs (one row per folder)

| Old folder | New folder | Files |
| --- | --- | --- |
| `results/part_b/` | `results/part_b/runs/` | 60 |
| `results/part_c/` | `results/part_c/runs/` | 420 |
| `results/part_c_pilot/` | `results/part_c/pilot/` | 20 |
| `results/part_d/` | `results/part_d/runs/` | 100 |
| `results/part_d_pilot/` | `results/part_d/pilot/` | 20 |
| `results/part_d_ste_tuning/` | `results/part_d/ste_tuning/` | 30 |
| `results/tuning/` | `results/tuning/runs/` | 666 |

## New files

- `docs/index.md`
- `docs/migration_map.md`
- `experiments/__init__.py`
- `experiments/part_b/__init__.py`
- `experiments/part_c/__init__.py`
- `experiments/part_d/__init__.py`
- `experiments/tuning/__init__.py`

## Edited in place

- `README.md`
- `docs/implementation_plan.md`
- Every script in `experiments/` that was moved also had its imports, path constants and message texts edited (git shows these as renames with small changes).
- `experiments/part_d/run.py` has a second small fix (commit `901acb0`): a lazy import inside `pilot()`.

## Notes

- `docs/migration_map.md` itself is new and not listed above.
- `results/part_d/part_d_report.txt` line 41 still reads "experiments/part_d_protocol.md". The generator string and the committed file are unchanged on purpose so that rebuilt reports stay byte-identical. The protocol is now `docs/protocols/part_d.md`.
- Generated reports record the commit they were made at, so a rebuild differs from the saved report in that hash only. Figure PDFs differ in their creation date only.
- `docs/protocols/*.md` keep their original text, with a dated addendum. Paths inside them are the paths at the time of writing.
- `docs/proposal.md` section 6 describes the layout as originally planned (flat `experiments/`). It is a planning document and was not changed.
- `experiments/part_d/test_reference.py` has no command-line options, so running it with `-h` runs it. It refuses to overwrite its output (exclusive create).
- Commands: run from the project folder as `python -m experiments.<part>.<script>`, for example `python -m experiments.part_d.run main`.

# Documentation restructure

The second restructure moved documentation only. Every move is a `git mv`; the contents of moved files are unchanged except for the path mentions listed under "Edited in place". The first section above describes the earlier restructure and keeps the paths of that time.

## Moved files

| Old path | New path |
| --- | --- |
| `docs/NEECAI_final_project.pdf` | `docs/assignment/NEECAI_final_project.pdf` |
| `docs/starter/check_solution.py` | `docs/assignment/starter/check_solution.py` |
| `docs/starter/moons_splits.npz` | `docs/assignment/starter/moons_splits.npz` |
| `docs/starter/project_ea.py` | `docs/assignment/starter/project_ea.py` |
| `docs/starter/project_mlp.py` | `docs/assignment/starter/project_mlp.py` |
| `docs/proposal.md` | `docs/planning/proposal.md` |
| `docs/implementation_plan.md` | `docs/planning/implementation_plan.md` |
| `docs/migration_map.md` | `docs/archive/migration_map.md` |

## New files

- `docs/methods.md` (from the Methods section of `README.md`)
- `docs/results.md` (from the results sections of `README.md`)
- `docs/reproducing.md` (from the Quick run and Reproducing sections of `README.md`)
- `docs/repository_layout.md` (from the Repository layout section of `README.md`)

## Edited in place

- `README.md`: shortened to a front page; the removed text moved to the new files above.
- `CLAUDE.md`: doc paths updated, one rule added.
- `docs/index.md`: rewritten for the new structure.
- `docs/planning/implementation_plan.md`: three path mentions updated.
- `docs/protocols/*.md`: one dated addendum line appended; the text above it is unchanged.

# Layout tidy (2026-12-09)

The third restructure moved `docs/` files into `guides/` and `reference/`, split `app/` into packages and merged the requirements files. Every move is a `git mv`. The first section above describes the first restructure and the second section the documentation restructure; both keep the paths of their time.

## Moved files

| Old path | New path |
| --- | --- |
| `docs/reproducing.md` | `docs/guides/reproducing.md` |
| `docs/demo.md` | `docs/guides/demo.md` |
| `docs/submission_checklist.md` | `docs/guides/submission_checklist.md` |
| `docs/methods.md` | `docs/reference/methods.md` |
| `docs/results.md` | `docs/reference/results.md` |
| `docs/traceability.md` | `docs/reference/traceability.md` |
| `docs/decisions.md` | `docs/reference/decisions.md` |
| `docs/glossary.md` | `docs/reference/glossary.md` |
| `docs/repository_layout.md` | merged into `docs/index.md` (file deleted) |
| `requirements-demo.txt` | merged into `requirements.txt` (file deleted) |
| `app/data.py` | `app/core/data.py` |
| `app/runner.py` | `app/core/runner.py` |
| `app/worker.py` | `app/core/worker.py` |
| `app/plots.py` | `app/core/plots.py` |
| `app/tab_overview.py` | `app/tabs/overview.py` |
| `app/tab_live.py` | `app/tabs/live.py` |
| `app/tab_part_b.py` | `app/tabs/part_b.py` |
| `app/tab_part_c.py` | `app/tabs/part_c.py` |
| `app/tab_part_d.py` | `app/tabs/part_d.py` |
| `app/test_smoke.py` | `app/tests/test_smoke.py` |

## New files

- `app/__init__.py`, `app/core/__init__.py`, `app/tabs/__init__.py`, `app/tests/__init__.py`
- `report/README.md`

## Edited in place

- `README.md`: shortened; links and demo command updated.
- `CLAUDE.md`: `docs/results.md` is now `docs/reference/results.md`.
- `docs/index.md`: now also holds the repository layout.
- `docs/reference/decisions.md`: one dated entry added.
- Moved docs: relative links rewritten and prose shortened; no table row, number, verdict or command was removed.
- `app/`: imports and `ROOT` depth changed; `app/app.py` puts the project folder on `sys.path`. Run the smoke test as `python -m unittest discover -s app/tests -t . -p test_smoke.py`.
