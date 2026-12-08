from experiments import common

import argparse

import numpy as np

from experiments.part_d import run as part_d

CHECKS = common.RESULTS / "part_d" / "part_d_checks.txt"
SEEDS = range(5)
EPSILONS = (1e-3, 1e-5, 1e-7)
POINTS = 50


def loss(module, P, X, T):
    return np.mean((module.forward(P, X)[1] - T) ** 2)


def shifted(P, key, index, amount):
    Q = {a: b.copy() for a, b in P.items()}
    Q[key][index] += amount
    return Q


def central(module, P, X, T, key, index, eps):
    return (loss(module, shifted(P, key, index, eps), X, T) - loss(module, shifted(P, key, index, -eps), X, T)) / (2 * eps)


def output_layer_error(module, seed, eps=1e-6):
    P = module.init_params(np.random.default_rng(seed))
    X, T = module.X_train[:POINTS], module.targets(module.y_train[:POINTS])
    G = module.gradients(P, X, T)
    worst = 0.0
    for key in ("Who", "bo"):
        for index in np.ndindex(P[key].shape):
            worst = max(worst, abs(central(module, P, X, T, key, index, eps) - G[key][index]))
    return worst


def hidden_report(module, seed, eps=1e-6):
    P = module.init_params(np.random.default_rng(seed))
    X, T = module.X_train, module.targets(module.y_train)
    G = module.gradients(P, X, T)
    nonzero = sum(central(module, P, X, T, key, index, eps) != 0.0
                  for key in ("Wih", "bh") for index in np.ndindex(P[key].shape))
    return bool(not G["Wih"].any() and not G["bh"].any()), nonzero, P["Wih"].size + P["bh"].size


def crossing(module, seed, eps):
    P = module.init_params(np.random.default_rng(seed))
    X, T = module.X_train[:1], module.targets(module.y_train[:1])
    P["bh"][0] = -float((X @ P["Wih"][:, [0]])[0, 0])
    return central(module, P, X, T, "bh", (0,), eps)


def analyse(module):
    lines = ["Part D gradient checks on the step network (made-up use of the initial weights, no training, no test data).",
             f"Initial weights of seeds {SEEDS[0]}-{SEEDS[-1]}; first {POINTS} training points for the output layer, all 600 for the hidden layer.", ""]
    errors = [output_layer_error(module, s) for s in SEEDS]
    lines.append(f"Output layer (Who, bo): largest difference between gradients() and central differences (step 1e-6): "
                 f"{max(errors):.2e}. This check is valid: the output layer is smooth.")
    lines.append("")
    lines.append("Hidden layer (Wih, bh), central differences with step 1e-6 on the full training set:")
    for s in SEEDS:
        zero, nonzero, total = hidden_report(module, s)
        lines.append(f"  seed {s}: gradients() exactly zero: {'yes' if zero else 'NO'}; finite differences nonzero for "
                     f"{nonzero} of {total} parameters")
    lines += ["", "A finite difference of zero equals the zero gradient only because the loss is piecewise constant. "
              "It carries no information about how the loss would change if a point crossed a threshold.", ""]
    lines.append("Threshold crossing on one training point (bias of hidden unit 1 set so that z = 0 exactly, seed 0):")
    for eps in EPSILONS:
        lines.append(f"  step {eps:.0e}: finite difference {crossing(module, 0, eps):.3e}; gradients() gives 0")
    lines.append("The difference is a fixed jump divided by 2 * step, so it grows without bound as the step shrinks "
                 "and never converges to the derivative. The finite-difference test of check_solution.py therefore "
                 "does not validate a hidden-layer gradient for step neurons. Only the output-layer check is meaningful.")
    return lines


def report():
    common.refuse_existing(CHECKS)
    commit = part_d.guard()
    modules = part_d.load_part_d()
    lines = analyse(modules["step"]) + ["", f"Checked at commit {commit}."]
    common.write_new(CHECKS, "\n".join(lines) + "\n")
    print("\n".join(lines))


def selftest():
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    modules = part_d.load_part_d()
    module = modules["step"]
    check(output_layer_error(module, 0) < 1e-7, "output-layer finite differences agree with gradients()")
    zero, nonzero, total = hidden_report(module, 0)
    check(zero and nonzero == 0 and total == 12, "hidden gradients are exactly zero and the differences at the initial point are zero")
    jumps = [crossing(module, 0, e) for e in EPSILONS]
    check(all(j != 0 for j in jumps) and abs(jumps[1]) > 50 * abs(jumps[0]) * 0.9 and abs(jumps[2]) > 50 * abs(jumps[1]) * 0.9,
          "a finite difference at a crossing grows as 1/step")
    lines = analyse(module)
    check(len(lines) > 10 and "does not validate" in lines[-1], "the report text is produced")
    print("part D checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="report", choices=("report", "selftest"))
    {"report": report, "selftest": selftest}[parser.parse_args().command]()
