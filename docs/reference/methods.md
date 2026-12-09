# Methods

How both methods are set up, how cost is counted, which seeds each part uses and what the Part D copies change.

## Settings

| | Backpropagation | Evolutionary algorithm |
| --- | --- | --- |
| Search | Mini-batch gradient descent with momentum | Generational, real-coded |
| Main settings | batch 16, learning rate 0.3, momentum 0.9 | population 30, tournament 5, BLX-0.5 with probability 0.7 |
| Variation | Shuffled mini-batches | Gaussian mutation with self-adaptive step size (start 0.3, floor 0.01) |
| Initialization | `init_params` | Normal(0, 1) per gene |
| Retention | Best network on validation | 2 elites; best genome on validation |

Both stop at validation accuracy ≥ 0.99, at 150,000 cost units, or after 30,000 units without progress.

**Cost** is counted in passes over the training set: one `fitness()` call is 1, one backprop epoch is 3.

## Seed ranges

- Tuning uses seeds 100 and above; the final selection used seeds 110–139.
- Part B: seeds 0–29, 30 runs per method.
- Part C: single runs and EA populations use seeds 0–29; restarts use 30 groups of 10 runs on seeds 1000–1299.
- Part D: seeds 0–19 per method.

## Part D step copies

Copies `project_mlp_step.py` and `project_ea_step.py` change only the hidden activation (and, in the backpropagation copy, use its true derivative, which is 0). The originals are unchanged. The step is `step(z) = 1 if z > 0 else -1`.
