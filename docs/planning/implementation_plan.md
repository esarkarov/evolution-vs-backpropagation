# Implementation Plan: Evolution vs Backpropagation

**Deadline:** December 15, 2026 (Moodle). **Our target:** submit on December 14.

Related documents: `docs/assignment/NEECAI_final_project.pdf` (official, highest priority), `proposal.md` (strategy and reasoning). This file covers the steps, order and status.

## Overview

| Stage | Content                          | Target date | Status                                       | Owner |
| ----- | -------------------------------- | ----------- | -------------------------------------------- | ----- |
| 0     | Repository setup                 | Dec 3       | In progress                                  |       |
| 1     | Part A: implementation           | Dec 4–5     | Implemented and reviewed                     |       |
| 2     | Tuning and freeze                | Dec 6       | Done: tuned and frozen                       |       |
| 3     | Part B: fair comparison          | Dec 7       | Experiments done, report section not written |       |
| 4     | Part C: 2-2-2 network            | Dec 8–9     | Experiments done, report section not written |       |
| 5     | Part D: step neurons             | Dec 10      | Experiments done, report section not written |       |
| 6     | Optional: neuron-aware crossover | Dec 11      | Only if on schedule                          |       |
| 7     | Report                           | Dec 11–13   | Not started                                  |       |
| 8     | Final check and submission       | Dec 14      | Not started                                  |       |

## Rules for every stage

- Algorithms use NumPy only. SciPy is for statistics, Matplotlib for figures.
- Do not change `targets`, `forward`, `accuracy`, `fitness`, `rmse`, data loading or the dataset.
- The test set is never used for training, tuning, stopping or selection.
- All randomness comes from `np.random.default_rng(seed)`.
- Cost: 1 per training-set `fitness` call, 3 per backprop epoch.
- Tuning uses seeds 100+. Official runs use seeds 0–29 (Part D: 20 seeds).
- Every reported number and figure comes from a script in `experiments/`.
- Run `python check_solution.py` after any change to the project files.
- Commit after each stage.
- Layout: protocols in `docs/protocols/`, scripts in `experiments/<part>/` run from the project folder with `python -m experiments.<part>.<script>`, results in `results/<part>/` and figures in `figures/<part>/`. See `docs/index.md`; old paths are in `docs/archive/migration_map.md`.

## Stage 0: Repository setup

- [x] Make the GitHub repository private and add group members
- [x] Add the original starter files to `docs/assignment/starter/`
- [x] Create `.venv` and run `pip install -r requirements.txt`
- [x] Run `python check_solution.py` and commit the baseline

**Done when:** every member can clone the repository and pass the checker.

## Stage 1: Part A

- [x] `gradients()` and `train()`: mini-batch gradient descent with momentum
- [x] `run_ea()`: tournament selection, blend crossover, self-adaptive Gaussian mutation, elitism
- [x] Checker passes with `HIDn = 4`
- [x] Independent review of both implementations
- [ ] Every member can explain the gradient and each EA operator
- [ ] Match operator justifications to the lecture slides

## Stage 2: Tuning and freeze

Full protocol: `docs/protocols/tuning.md`.

- [x] Commit the protocol and scripts before the first run
- [x] Pilot: starting settings, seeds 100–109; stop if a stop rule triggers
- [x] Screening: 18 settings per method, seeds 100–109
- [x] Final: starting setting plus 4 best others, seeds 110–139
- [x] Select each winner by lowest ERT
- [ ] Report the earlier sanity pilot and the EA's 18/324 grid coverage
- [x] Approve new defaults, rerun the checker, commit and tag the frozen version
- [x] Review patience and budget for large populations before Part C (pilot check did not trigger; same budget and patience kept)

**Done when:** settings, stopping rule and budget are written down and frozen.

## Stage 3: Part B (2-4-2)

- [x] Write down hypotheses before running
- [x] Run 30 seeds (0–29) per method on one machine
- [ ] Timing runs not competing for CPU (not verified: only 1 of 10 rounds met the benchmark condition)
- [x] Per method: success rate, median and interquartile range of cost to target, ERT
- [x] Mann–Whitney U and A₁₂, with failed runs kept as infinite cost
- [x] Bootstrap intervals for ERT and the cost ratio
- [x] ECDF of cost to target (log cost axis)
- [x] Decision boundary of one network per method
- [x] Test accuracy of the 30 kept networks per method, once: median and minimum
- [x] Wall-clock time as a secondary measure (reported with the slow-round warning)
- [x] Conclusion sentence: how many times cheaper, with both success rates (in `results/part_b/part_b_report.txt`)
- [ ] Write the Part B report section
- [ ] Another member reviews the `part-b` branch

Note for the report: backprop checks validation every 3 cost units, the EA every `pop_size − n_elites` units.

## Stage 4: Part C (2-2-2)

- [x] Scripts set `HIDn = 2` in both modules, and `individual_size = 12` for the EA
- [x] 30 seeds per method with Part B settings; success rates
- [x] Stuck backprop run: training curve, decision boundary, explanation
- [x] Stuck-run analysis: gradient norm, saturation, Hessian eigenvalues, loss along a line to a solution
- [x] Restarts: 30 disjoint groups of 10 seeds; success rate and total cost
- [x] EA population sizes 30, 200 and 1000
- [x] Compare large population and restarts by ERT
- [ ] Write the Part C report section

## Stage 5: Part D (step neurons, H=4)

- [x] Copy to `project_mlp_step.py` and `project_ea_step.py`
- [x] Use the step function in the hidden layer and its true derivative in `gradients`
- [x] Explain why the finite-difference check is not meaningful (`results/part_d/part_d_checks.txt`)
- [x] 20 seeds per method; validation and test accuracy (test set evaluated once)
- [x] Record how far each weight group moves
- [x] Control: tanh network with a frozen hidden layer
- [x] Bonus: straight-through estimator on the same seeds (learning rate tuned on seeds 100–109; chose the default)
- [ ] Write the Part D report section

## Stage 6: Optional extension

- [ ] Compare neuron-aware crossover with blend crossover, reported separately from the official comparison

Skip this stage if the report has not started by December 11.

## Stage 7: Report (at most 6 pages plus appendix)

| Section                                               | Length          |
| ----------------------------------------------------- | --------------- |
| Methods, including settings, stopping rule and tuning | about 1 page    |
| Part B                                                | about 1.5 pages |
| Part C                                                | about 1.5 pages |
| Part D                                                | about 1 page    |
| Conclusion: when evolution, and at what cost          | about 0.5 page  |

- [ ] Each table and figure states the number of seeds
- [ ] Each claim is backed by a number from our code
- [ ] Limitations are stated, including validation being used for both selection and success

## Stage 8: Submission

- [ ] Clean clone, then regenerate every number and figure using the README commands
- [ ] Part A files in the zip use `HIDn = 4` and pass the checker
- [ ] Zip contains Part A files, experiment scripts, Part D copies and the report PDF
- [ ] Upload to Moodle and confirm the upload

## Team workflow

1. Put a name in the Owner column before starting a stage.
2. Work on a branch per stage and have another member review it.
3. Do not edit frozen settings without agreement from the group.
4. Update the status and checkboxes in this file when a stage changes.
