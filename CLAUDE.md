# NEECAI final project: Evolution vs Backpropagation

Sources of truth, in order: docs/NEECAI_final_project.pdf, docs/proposal.md, the starter interfaces.

## Rules
- Algorithms use NumPy only. SciPy only for statistics, Matplotlib only in experiment scripts.
- Never change targets, forward, accuracy, fitness, rmse, data loading or the dataset.
- Never use the test set for training, tuning, stopping or selection.
- All randomness via np.random.default_rng(seed). Tuning seeds are 100+.
- Cost: 1 per training-set fitness call, 3 per backprop epoch.
- Part A is the frozen baseline. Ask before changing it.
- Every reported number and figure must come from a script in experiments/.
- Never claim a test or result that was not run.
- No unnecessary comments in source code.
- Run python check_solution.py after any change to the project files.
