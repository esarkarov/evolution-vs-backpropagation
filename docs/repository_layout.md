# Repository layout

| Path | Content |
| --- | --- |
| `project_mlp.py` | Backpropagation: `gradients()`, `train()` |
| `project_ea.py` | EA: `run_ea()` and its operators |
| `project_mlp_step.py`, `project_ea_step.py` | Part D copies with a step in the hidden layer |
| `check_solution.py` | Provided self-check |
| `moons_splits.npz` | Provided data: 600 train, 200 validation, 200 test |
| `experiments/common.py` | Shared helpers |
| `experiments/tuning/`, `part_b/`, `part_c/`, `part_d/` | Experiment scripts, run as `python -m experiments.<part>.<script>` |
| `results/<part>/` | Logs, summaries and reports; `runs/` saved runs, `pilot/`, `ste_tuning/` (Part D) |
| `figures/<part>/` | Figures made by the experiment scripts |
| `docs/` | `assignment/` (PDF, original starter files), `planning/` (proposal, implementation plan), `protocols/`, `archive/` (migration map), `index.md`, `methods.md`, `results.md`, `reproducing.md`, `repository_layout.md` |

Every command runs from the project folder. See [docs/index.md](index.md) for the full map and [docs/archive/migration_map.md](archive/migration_map.md) for the old paths.

## Conventions

- `experiments/<part>/` holds the scripts of one part (`tuning`, `part_b`, `part_c`, `part_d`). Run them from the project folder as `python -m experiments.<part>.<script>`.
- `results/<part>/` holds the logs, summaries and reports of one part. `runs/` holds the saved runs, `pilot/` the pilot, and `ste_tuning/` the straight-through tuning (Part D).
- `figures/<part>/` holds the figures of one part.
- Results and figures are written only by the scripts. Existing outputs are never overwritten; see [reproducing.md](guides/reproducing.md).
