# NEECAI Technical Proposal: Evolution vs Backpropagation

## 1. Requirements and constraints

The task is a controlled comparison: same data, network, targets and accuracy, with only the weight search differing. Nothing proposed here has been run as an experiment yet.

| Requirement                | Detail                                                                    | Pitfall                                                                                                                          |
| -------------------------- | ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| NumPy only                 | SciPy allowed only for Part B statistics                                  | Pulling in plotting or ML helpers inside the algorithm files; keep Matplotlib in experiment scripts and confirm it is acceptable |
| Shared functions unchanged | `targets`, `forward`, `accuracy`, `fitness`, `rmse`                       | Replacing `fitness` with a vectorized population version                                                                         |
| Interfaces                 | `train(seed)` and `run_ea(seed)` return a model and a 3-column history    | Extra arguments need defaults equal to the final settings                                                                        |
| Cost                       | 1 per training-set fitness call; 3 per backprop epoch                     | Uncounted initial population; comparing generations to epochs                                                                    |
| Data use                   | Train to optimize, validation to stop and select, test once at the end    | Tuning after seeing test results                                                                                                 |
| Target                     | Validation accuracy ≥ 0.99 (198 of 200)                                   | Accuracy needs both output signs correct, so it is not an argmax                                                                 |
| Seeds                      | 30 per method (B, C), 20 (D), all via `default_rng(seed)`                 | Global `np.random`, or a generator created at import                                                                             |
| Deliverables               | Zip with code and a PDF of at most 6 pages plus appendix, due December 15 | Figures that no script regenerates                                                                                               |

Facts checked in the supplied files:

- The three splits are balanced and share no points. A linear least-squares fit scores 85% on validation, so the checker's 0.80 threshold is weak.
- `init_params` sets all biases to zero and scales weights by 1/√fan-in.
- `individual_size` is computed at import. Part C scripts must set both `HIDn = 2` and `individual_size = 12`.
- The checker runs each training function twice and poisons only the module's test variables. Reloading the `.npz` inside training would evade it and still break the rules.

## 2. Baseline strategy

Build the plainest correct version of each method first, and add extensions only after both pass the checker.

**Backpropagation.** With n samples and 2 outputs, the gradient is:

```latex
\delta_o = \frac{2(O-T)}{2n}\odot(1-O^2),\qquad \delta_h = (\delta_o W_{ho}^{\top})\odot(1-H^2)
```

```latex
\nabla W_{ho}=H^{\top}\delta_o,\quad \nabla b_o=\textstyle\sum_n\delta_o,\quad \nabla W_{ih}=X^{\top}\delta_h,\quad \nabla b_h=\textstyle\sum_n\delta_h
```

Train with shuffled mini-batches and momentum. Keep a copy of the best network by validation accuracy, breaking ties by lower train RMSE.

**Evolutionary algorithm.** A generational real-coded EA: tournament selection, blend crossover, Gaussian mutation and elitism. Fitness is training RMSE. Each generation, only the best-by-training individual is checked on validation. This gives both methods one validation look per history row. Screening the whole population on validation would be free in cost units and would bias the comparison.

## 3. Differentiation opportunities

The strongest distinction is testing stated hypotheses about why each method behaves as it does. A more elaborate optimizer adds much less. All five ideas are optional.

| Idea                                       | Effort        | Value                          | Priority          |
| ------------------------------------------ | ------------- | ------------------------------ | ----------------- |
| D1. Anatomy of the stuck solution (Part C) | Low           | High                           | Do                |
| D2. Frozen-feature control (Part D)        | Low           | High                           | Do                |
| D3. Neuron-aware crossover ablation        | Medium        | High, neuro-evolution specific | Do after baseline |
| D4. Statistical rigor beyond the minimum   | Low           | Medium to high                 | Do                |
| D5. Diversity and step-size tracking       | Low to medium | Medium                         | If time allows    |

### D1. Anatomy of the stuck solution

- **Idea:** at a stuck 2-2-2 run, measure gradient norm, hidden saturation and the eigenvalues of the 12×12 Hessian (finite differences of `gradients`). Plot the loss on a line from the stuck weights to a solved network.
- **Why:** it tests whether the run sits in a local minimum, near a saddle or on a flat region.
- **Difference:** typical reports show a boundary and say "local minimum".
- **Drawback:** the line plot shows one path only, so a barrier on it does not prove no downhill path exists. Network symmetries also make the chosen solved network matter.

### D2. Frozen-feature control

- **Idea:** compare step-neuron backprop with a tanh network whose hidden layer is frozen at initialization. Record how far each weight group moves.
- **Why:** step backprop can train only the output layer. With zero initial biases, all four frozen hidden boundaries pass through the origin, while the data mean is near (0.49, 0.24).
- **Difference:** it separates "hidden layer cannot learn" from "step features are worse than tanh features".
- **Drawback:** a diagnostic, not a third competitor. A variant with random biases changes the shared initialization, so label it as an extension.

### D3. Neuron-aware crossover

- **Idea:** exchange whole hidden neurons (incoming weights, bias, outgoing weights) and compare with gene-wise blend crossover. For hidden neuron j with H=4, the genes are j, 4+j, 8+j, 12+2j and 13+2j.
- **Why:** hidden neurons can be permuted and sign-flipped without changing the function: 384 equivalent genomes for H=4 and 8 for H=2. Blending mismatched parents can destroy both (competing conventions).
- **Difference:** it uses the network's structure instead of treating the genome as 22 unrelated numbers.
- **Drawback:** it may show no gain on a network this small. A null result is still reportable. Aligning neurons before crossover is a further step I would not start with.

### D4. Statistical rigor

- **Idea:** tune on seeds 100 and above, add bootstrap confidence intervals for ERT and the cost ratio, and plot ECDFs for targets 0.95, 0.97 and 0.99.
- **Why:** tuning on the evaluation seeds gives optimistic results, and ERT from 30 runs is noisy.
- **Difference:** uncertainty is shown, not only point estimates.
- **Drawback:** the extra targets reuse runs that stop at 0.99, and are secondary to the official one.

### D5. Diversity and step size

- **Idea:** log mean pairwise genome distance, mutation step size and success rate per generation.
- **Why:** it supports or refutes "larger populations stay diverse longer".
- **Drawback:** genome distance overstates diversity because equivalent networks can be far apart.

**Not recommended:** CMA-ES, NEAT, island models, memetic EA plus gradient hybrids, or Adam with several schedules. They cost time, blur the comparison and are hard to justify in six pages.

## 4. Recommended configurations

These are untuned starting values. The final ones come from a logged search on tuning seeds.

| Backprop setting | Start         | Search                             | Reason                                                            |
| ---------------- | ------------- | ---------------------------------- | ----------------------------------------------------------------- |
| Batch size       | 32            | 16, 32, 600                        | Many updates per counted epoch; noise may help leave flat regions |
| Learning rate    | 0.1           | 0.03, 0.1, 0.3                     | The mean loss over all entries keeps gradients small              |
| Momentum         | 0.9           | 0, 0.9                             | Damps oscillation and speeds progress on plateaus                 |
| Schedule         | Constant      | Add decay only if curves oscillate | One less thing to justify                                         |
| Initialization   | `init_params` | Fixed                              | Keeps the supplied design                                         |

| EA setting     | Start                                                                         | Search                               | Reason                                          |
| -------------- | ----------------------------------------------------------------------------- | ------------------------------------ | ----------------------------------------------- |
| Population     | 50                                                                            | 30, 50, 100                          | Enough generations within budget                |
| Initialization | Normal(0, 1) per gene                                                         | Scale 0.5, 1, 2                      | Covers near-linear to saturated units           |
| Selection      | Tournament of 3                                                               | 2, 3, 5                              | Rank-based, with adjustable pressure            |
| Crossover      | BLX-0.5, probability 0.7                                                      | 0, 0.7; D3 variant                   | Real-coded, can explore outside the parents     |
| Mutation       | Gaussian on all genes, one self-adaptive step size per individual (start 0.3) | Start 0.1, 0.3, 1; small lower bound | Step size shrinks as the search needs it        |
| Replacement    | Generational, 2 elites with cached fitness                                    | 1, 2                                 | Never loses the best; elites cost nothing again |

**Stopping rule, both methods.** Stop at the first of: validation target reached; 150,000 cost units; or 30,000 units without progress. Progress means higher best validation accuracy, or best train RMSE lower by more than 0.0001.

The common budget equals 50,000 backprop epochs or about 3,000 generations at population 50. It also equals 10 restarts of 15,000 units in Part C. Fix it after a pilot and before the 30-seed runs, because ERT depends on it.

## 5. Experimental strategy

Write down hypotheses and settings before the final seeds, then report whether each held.

| Part | Mandatory                                                                                                           | Optional addition                      | Hypothesis to test                                                            |
| ---- | ------------------------------------------------------------------------------------------------------------------- | -------------------------------------- | ----------------------------------------------------------------------------- |
| A    | Both methods, checker passes                                                                                        | Logged tuning on seeds 100+            | None; this is correctness                                                     |
| B    | Seeds 0–29, success rate, median, IQR, ERT, ECDF, Mann–Whitney, A₁₂, boundaries, test median and minimum, wall time | D4; D3 ablation reported separately    | Backprop reaches the target more cheaply on H=4                               |
| C    | 30 seeds each, stuck run, 10-seed restarts, 3 population sizes (30, 200, 1000), ERT                                 | D1; D5                                 | A larger population raises success but not necessarily lowers ERT             |
| D    | Step copies, true derivative, 20 seeds, validation and test accuracy                                                | D2; straight-through estimator (bonus) | Only output weights move under true-gradient backprop; EA changes all weights |

Protocol decisions:

- **Restarts:** one set of 10 seeds gives a single yes or no. Use 300 runs as 30 disjoint groups of 10, with seeds listed. Report the cost of running all 10, and separately of stopping at first success.
- **Population sizes:** change only the population. Keep tournament size, elites and the budget fixed, and state that selection pressure relative to size then differs.
- **Part D finite differences:** the hidden-layer loss is piecewise constant. Differences are 0 almost everywhere or jump when a point crosses a threshold, so they say nothing useful. The output-layer check remains valid.
- **Straight-through estimator:** pass the derivative as 1 through `step`. Compare it with true-gradient backprop and the EA on the same 20 seeds. A clipped variant is not needed.

## 6. Project organization

Keep the required files flat so the checker and imports work unchanged, and separate running experiments from drawing figures.

```text
project/
  moons_splits.npz  check_solution.py
  project_mlp.py    project_ea.py
  project_mlp_step.py  project_ea_step.py
  experiments/
    common.py   tune.py   part_b.py   part_c.py   part_d.py
    stats.py    figures.py
  results/      (.npz per run set, tuning log as .csv)
  figures/
  report/
  README.md     (commands that regenerate everything)
```

Each saved run holds its seed, settings, history, final weights and wall time. Test accuracy is computed in one final script. Measure wall time on one machine without other load. A single evaluation took about 17 µs here, so the planned runs should be affordable.

## 7. Risk analysis

The likeliest damage comes from the statistics and the protocol, not the algorithms.

| Risk                                                                        | Effect                                       | Prevention                                            |
| --------------------------------------------------------------------------- | -------------------------------------------- | ----------------------------------------------------- |
| `np.percentile` with infinite costs returns `nan` in some cases (confirmed) | Broken median or IQR                         | Use a rank-based quantile, report "not reached"       |
| Every run of both methods fails                                             | Mann–Whitney variance is 0, division by zero | Report success rates only for that case               |
| ERT charges successful runs their full history                              | Wrong ERT                                    | Successes: cost to target; failures: all cost spent   |
| No successes                                                                | ERT undefined                                | Report as infinite, with total cost spent             |
| ECDF normalized by successes only                                           | Hides failures                               | Divide by all runs                                    |
| Gradient factor or transpose error                                          | Silent slow learning                         | Finite-difference check at H=4 and H=2                |
| History column 2 is current, not kept, accuracy                             | Wrong interface                              | Log the kept model's accuracy                         |
| Validation used to select and to measure success                            | Optimistic success                           | State it; use test only as the final check            |
| Stall in Part C treated as a bug                                            | Grade deduction                              | Explain it with D1                                    |
| Optional variant replaces the main EA after final seeds                     | Selection bias                               | Freeze the main EA; report ablations as extra         |
| p-value read as effect size                                                 | Grade deduction                              | Report p and A₁₂ separately; check A₁₂ = 1 − U/(n₁n₂) |
| Too many extensions for the page limit                                      | Weak core report, missed deadline            | Drop D5 first, then D3                                |

## 8. Recommendation

Build a modest baseline, then make the project distinctive through D1, D2 and D4, with D3 as the single neuro-evolution extension. The story becomes: what each method can change, where it gets stuck, and what reliability costs.

Other groups may reach similar ideas with similar tools. Your own tuning log, hypotheses (including failed ones) and interpretation will set the work apart. Check the course policy on AI assistance, and make sure each member can defend every choice.

| Phase                 | Dates     | Exit condition                   |
| --------------------- | --------- | -------------------------------- |
| Baseline              | Dec 4–5   | Checker passes both files        |
| Tuning, then freeze   | Dec 6     | Settings and budget written down |
| Parts B and C         | Dec 7–9   | Results saved; D1 done           |
| Part D                | Dec 10    | D2 and bonus done                |
| D3, if on schedule    | Dec 11    | Otherwise skip                   |
| Report and submission | Dec 12–14 | Clean rerun from the README      |

Lecture material to consult before writing justifications (I have not seen it):

- Lecture 5: fair comparison, ERT, effect sizes and power.
- Lectures covering selection pressure, real-coded crossover, self-adaptive mutation, elitism and diversity.
- Any lecture on neural network encoding and competing conventions.
- Lectures 1–6 on when evolution is preferable to gradients.

To agree before implementation:

- [ ] Scope: D1, D2 and D4, with D3 conditional
- [ ] Stopping rule and 150,000 budget, subject to a pilot
- [ ] Tuning seeds starting at 100
- [ ] 300 runs for the restart analysis
- [ ] Group members and who owns each part
