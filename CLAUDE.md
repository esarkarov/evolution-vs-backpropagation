# NEECAI final project: Evolution vs Backpropagation

Sources of truth, in order: docs/assignment/NEECAI_final_project.pdf, docs/planning/proposal.md, the starter interfaces.

## Rules
- Algorithms use NumPy only. SciPy only for statistics, Matplotlib only in experiment scripts.
- Never change targets, forward, accuracy, fitness, rmse, data loading or the dataset.
- Exception, Part D only: project_mlp_step.py and project_ea_step.py are copies that replace the hidden tanh by a step in forward and, in the MLP copy, use its true derivative in gradients. Nothing else in them changes. project_mlp.py and project_ea.py stay byte-identical.
- Never use the test set for training, tuning, stopping or selection.
- All randomness via np.random.default_rng(seed). Tuning seeds are 100+.
- Cost: 1 per training-set fitness call, 3 per backprop epoch.
- Part A is the frozen baseline. Ask before changing it.
- Every reported number and figure must come from a script in experiments/.
- Numbers in docs/reference/results.md must come from scripts and files in results/.
- Never claim a test or result that was not run.
- No unnecessary comments in source code.
- Run python check_solution.py after any change to the project files.
