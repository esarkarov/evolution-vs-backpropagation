# Glossary

Terms as this project uses them. The definitions follow [methods.md](methods.md) and the protocols in [protocols/](../protocols).

**Cost unit.** One pass over the training set. One `fitness()` call costs 1 and one backpropagation epoch costs 3, so the two methods are compared on the same scale ([methods.md](methods.md)).

**ERT (expected running time).** All cost spent by a setting's runs, failed runs included, divided by its number of successes. With no success, ERT is infinite and is reported as "not reached" ([protocols/part_b.md](../protocols/part_b.md), Definitions).

**Success rate.** The number of runs that reach validation accuracy at least 0.99, divided by the number of runs ([protocols/part_b.md](../protocols/part_b.md)).

**Exact interval.** The Clopper-Pearson 95% interval for a success rate, used in Parts C and D ([protocols/part_c.md](../protocols/part_c.md), Statistics).

**Bootstrap interval.** A 95% interval for an ERT or an ERT ratio from 10,000 resamples of the runs with `default_rng(100)`, using rank-based percentiles ([protocols/part_b.md](../protocols/part_b.md), Statistics).

**Mann-Whitney U.** A rank test of whether one method's costs to target tend to be lower than the other's. Part B applies it, two-sided, to the 30 costs to target of each method; failed runs count as infinite cost ([protocols/part_b.md](../protocols/part_b.md)).

**A12.** The probability that a random backpropagation run reaches the target more cheaply than a random EA run, ties counting half. It equals 1 - U/900 for 30 runs per method ([protocols/part_b.md](../protocols/part_b.md)).

**ECDF.** Empirical cumulative distribution function: the share of runs that have reached the target by a given cost. The figures plot it on a logarithmic cost axis and divide by all runs, so failed runs keep the curve below 1 ([protocols/part_b.md](../protocols/part_b.md), Figures). This is the standard definition; the protocol only describes how it is plotted.

**Stuck run.** A backpropagation run on the 2-2-2 network that did not reach the target, chosen by a rule fixed in advance: among the failed runs on seeds 0-29, the one at the lower median kept validation accuracy, ties to the lowest seed ([protocols/part_c.md](../protocols/part_c.md), Stuck-run analysis).

**Saddle or plateau.** Two ways a gradient method can stop making progress without being at a minimum: a saddle point, where the loss curves up in some directions and down in others, and a plateau, a flat region of the loss. The proposal asks whether a stuck run sits in a local minimum, near a saddle or on a flat region ([planning/proposal.md](../planning/proposal.md)); the Part C analysis uses the gradient norm and the Hessian eigenvalues to look at this. These are standard definitions, not taken from the protocols.

**Restart.** Running backpropagation again from a new seed. A restart group holds 10 runs on consecutive seeds and keeps the run with the highest kept validation accuracy. Its cost is the sum over all 10 runs (primary) or up to and including the first success (secondary) ([protocols/part_c.md](../protocols/part_c.md), Restart groups).

**Step neuron.** A hidden unit with `step(z) = 1 if z > 0 else -1` instead of tanh ([methods.md](methods.md)). Its true derivative is 0, so backpropagation sends no gradient to the hidden layer.

**Straight-through estimator.** A bonus variant of backpropagation for step neurons. It passes a derivative of 1 through the step and does not clip it, so the gradient is a biased estimate and not the true gradient ([protocols/part_d.md](../protocols/part_d.md), Methods and seeds).

**Frozen control.** A diagnostic run of backpropagation on the tanh network with the hidden gradients set to zero, so only `Who` and `bo` can change ([protocols/part_d.md](../protocols/part_d.md), Methods and seeds).

**Elite.** One of the best individuals copied unchanged into the next generation. The EA keeps 2 elites per generation, with their fitness cached so they cost nothing again ([methods.md](methods.md); [planning/proposal.md](../planning/proposal.md)).

**BLX crossover.** Real-coded blend crossover: each child gene is drawn uniformly from the range between the parents' genes, widened on both sides by a fraction alpha of that range. The project uses BLX-0.5 (alpha 0.5), applied with probability 0.7 ([methods.md](methods.md)). The formula is the standard one, not taken from the protocols.

**Self-adaptive mutation.** Gaussian mutation of all genes whose step size is part of the individual and changes with it. Each individual carries one step size, starting at 0.3 with a floor of 0.01 ([methods.md](methods.md); [planning/proposal.md](../planning/proposal.md)).
