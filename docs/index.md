# Documentation index

Map of the documentation and of the repository layout. Run every command from the project folder.

| Path                                                                       | Content                                                                                                                                                |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [../README.md](../README.md)                                               | Front page: status, quick start, key results, rules, use of AI tools.                                                                                  |
| [guides/](guides/reproducing.md)                                           | `reproducing.md` (all commands), `demo.md` (Streamlit app).                                                                                            |
| [reference/](reference/results.md)                                         | `methods.md`, `results.md`, `traceability.md` (number to script and file), `decisions.md`, `glossary.md`.                                              |
| [protocols/](protocols/tuning.md)                                          | Protocols written before the runs, with dated addenda: `tuning.md`, `part_b.md`, `part_c.md`, `part_d.md`.                                             |
| [planning/](planning/proposal.md)                                          | `proposal.md` (strategy), `implementation_plan.md` (stages, status).                                                                                   |
| [assignment/](assignment/NEECAI_final_project.pdf)                         | The assignment PDF and the original starter files.                                                                                                     |
| `project_mlp.py`, `project_ea.py`, `check_solution.py`, `moons_splits.npz` | Frozen Part A files.                                                                                                                                   |
| `project_mlp_step.py`, `project_ea_step.py`                                | Part D copies with a step in the hidden layer.                                                                                                         |
| `experiments/`                                                             | `common.py` and the scripts of `tuning/`, `part_b/`, `part_c/`, `part_d/`, run as `python -m experiments.<part>.<script>`.                             |
| `results/<part>/`, `figures/<part>/`                                       | Logs, summaries, reports and figures written by the scripts; `runs/` holds saved runs, `pilot/` and `ste_tuning/` the Part C/D extras.                 |
| `app/`                                                                     | Streamlit demo: `app.py`, `ui.py`, `core/`, `tabs/`, `tests/`. Hosted demo: https://evolution-vs-backpropagation-8k8f8kyxq8gulhtu7ctwqm.streamlit.app/ |
| [../report/](../report/README.md)                                          | The final report PDF file.                                                                                                                             |
| `requirements.txt`                                                         | numpy, scipy, matplotlib, streamlit.                                                                                                                   |

The test set is used once per part, after everything else is committed; see [methods.md](reference/methods.md) and [protocols/](protocols/part_b.md).
