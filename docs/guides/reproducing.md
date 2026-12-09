# Reproducing

## Quick run

```bash
python project_mlp.py
python project_ea.py
```

Each trains one network with seed 0 and prints train and validation accuracy.

## Reproducing the results

Windows (Command Prompt), from the project folder, with the virtual environment active. The results here were made with Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2.

**Git is not required.** The scripts also run from a plain zip:

- Without a `.git` folder or without Git, they verify `project_mlp.py`, `project_ea.py`, `check_solution.py` and `moons_splits.npz` against the SHA-256 hashes of `part-a-frozen` (line endings of `.py` files normalized) and record the commit as `unavailable`. Changes to `experiments/` cannot be detected.
- With Git, they compare those files with the tag `part-a-frozen` and refuse to run if they or `experiments/` have uncommitted changes.

**Existing results are never overwritten.** Reproduce into a separate folder outside the project, using two environment variables:

| Variable | Meaning | Default |
| --- | --- | --- |
| `NEECAI_OUTPUT` | Folder that receives `results/` and `figures/` | the project folder |
| `NEECAI_SOURCE` | Folder whose `results/` holds saved runs and logs to read | the output folder |

Use a new or empty output folder each time. The variables stay set until you clear them or close the window.

The rule that the test set is used once is a procedural rule for our own run. The scripts refuse to overwrite outputs in the output folder, and reproducing into a separate folder is allowed.

### Self-tests on made-up data

```bat
python -m experiments.part_b.stats selftest
python -m experiments.part_b.timing selftest
python -m experiments.part_b.figures selftest --out "%TEMP%\part_b_figures"
python -m experiments.part_b.test_eval selftest
```

### Rebuild from the saved runs, without training

```bat
set "NEECAI_SOURCE=."
set "NEECAI_OUTPUT=..\neecai_rebuild"
python -m experiments.tuning.run report
python -m experiments.part_b.stats
python -m experiments.part_b.timing report
python -m experiments.part_b.figures
python -m experiments.part_b.test_eval
set "NEECAI_SOURCE="
set "NEECAI_OUTPUT="
```

The last script evaluates the saved networks on the test set again, to reproduce the reported numbers. Leave it out if you do not need them.

### Rerun everything from nothing

```bat
set "NEECAI_SOURCE="
set "NEECAI_OUTPUT=..\neecai_rerun"
python -m experiments.tuning.run 0
python -m experiments.tuning.run 1
python -m experiments.tuning.run 2
python -m experiments.tuning.run repro
python -m experiments.tuning.run freeze
python -m experiments.tuning.run report
python -m experiments.part_b.run
python -m experiments.part_b.stats
python -m experiments.part_b.timing
python -m experiments.part_b.figures
python -m experiments.part_b.test_eval
set "NEECAI_OUTPUT="
```

- Run the commands one at a time and stop if one reports an error.
- `experiments.tuning.run`, `experiments.part_b.run` and `experiments.part_b.timing` skip work already logged in the output folder, so an interrupted command can be run again.
- **Timing depends on the machine and its load**, so wall times and the accepted rounds will differ. Run it on an idle, plugged-in computer.
- **`experiments.part_b.test_eval` comes last and refuses to run if any of its three output files exists** in the output folder, or if an earlier output is missing there. With Git, it also refuses if anything is uncommitted.
- Reproducing must not lead to any change of setting, seed or selection.

### Rerun Part C

Part C runs in its own process, after the Part B steps. It reads only code and data, so it does not need Part B results. Use a new output folder.

```bat
set "NEECAI_SOURCE="
set "NEECAI_OUTPUT=..\neecai_rerun_c"
python -m experiments.part_c.run selftest
python -m experiments.part_c.stats selftest
python -m experiments.part_c.stuck_run selftest
python -m experiments.part_c.figures selftest --out ..\neecai_selftest_c
python -m experiments.part_c.run pilot
python -m experiments.part_c.run main
python -m experiments.part_c.stats
python -m experiments.part_c.stuck_run
python -m experiments.part_c.figures
set "NEECAI_OUTPUT="
```

- `experiments.part_c.run main` needs the finished pilot and its report, runs 6 workers in parallel and logs every run. Run it again to continue an interrupted run. The 420 runs take a long time, and about 32 MB of run files are written.
- Part C reports no wall time, so parallel runs are fine.

### Rerun Part D

Part D runs in its own process. It reads only code and data. The two copies `project_mlp_step.py` and `project_ea_step.py` are checked by SHA-256 and against the original files (tag `part-d-copies-frozen` with Git). Use a new output folder.

```bat
set "NEECAI_SOURCE="
set "NEECAI_OUTPUT=..\neecai_rerun_d"
python -m experiments.part_d.run selftest
python -m experiments.part_d.stats selftest
python -m experiments.part_d.movement selftest
python -m experiments.part_d.checks selftest
python -m experiments.part_d.figures selftest --out ..\neecai_selftest_d
python -m experiments.part_d.ste_tuning selftest
python -m experiments.part_d.test_eval selftest
python -m experiments.part_d.run pilot
python -m experiments.part_d.ste_tuning
python -m experiments.part_d.run main
python -m experiments.part_d.stats
python -m experiments.part_d.checks
python -m experiments.part_d.movement
python -m experiments.part_d.figures
python -m experiments.part_d.test_eval
python -m experiments.part_d.test_reference
set "NEECAI_OUTPUT="
```

- `experiments.part_d.run main` needs the finished pilot and the straight-through tuning summary, runs 6 workers in parallel and logs every run. Run it again to continue an interrupted run.
- `experiments.part_d.stats`, `experiments.part_d.checks`, `experiments.part_d.movement` and `experiments.part_d.figures` read the Part B runs for the tanh reference rows; set `NEECAI_SOURCE` to a folder holding them if the output folder does not.
- **`experiments.part_d.test_eval` comes last and refuses to run if its outputs exist**, if an earlier output is missing, or (with Git) if anything is uncommitted. It evaluates the test set once. `experiments.part_d.test_reference` only quotes Part B's saved test accuracies and needs `results/part_b/part_b_test.csv` in the source folder.
- Reproducing must not lead to any change of setting, seed or selection.

On macOS or Linux, use `/` in paths and `export NEECAI_OUTPUT=../neecai_rerun` (clear with `unset NEECAI_OUTPUT`).
