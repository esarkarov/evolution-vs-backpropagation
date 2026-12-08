from experiments import common

import argparse
import sys

import numpy as np

from experiments.part_b import run as part_b
from experiments.part_d import run as part_d
from experiments.part_d import checks as part_d_checks
from experiments.part_d import figures as part_d_figures
from experiments.part_d import movement as part_d_movement
from experiments.part_d import stats as part_d_stats

OUTPUT = common.RESULTS / "part_d" / "part_d_test.csv"
SUMMARY = common.RESULTS / "part_d" / "part_d_test_summary.csv"
REPORT = common.RESULTS / "part_d" / "part_d_test_report.txt"
REQUIRED = (part_d_stats.REPORT, part_d_stats.SUMMARY, part_d_movement.MOVEMENT, part_d_checks.CHECKS,
            *(part_d_figures.FIGURES / name for name in part_d_figures.OUTPUT_FILES))


def accuracy_of(config, weights, modules, data):
    spec = part_d.CONFIGS[config]
    if spec["method"] == "ea":
        return modules["ea"].accuracy(weights["genome"], data)
    return modules[spec["module"]].accuracy(weights, data)


def evaluate(rows, weights, modules, data):
    result = []
    for config in part_d.REPORTED:
        for row in rows[config]:
            seed = int(row["seed"])
            result.append(dict(config=config, seed=seed, reached_target=int(row["success"] == "1"),
                               valid_accuracy=float(row["best_valid_acc"]), test_points=len(data[1]),
                               test_accuracy=float(accuracy_of(config, weights[config, seed], modules, data))))
    return result


def summarise(result):
    summary = []
    for config in part_d.REPORTED:
        values = [r["test_accuracy"] for r in result if r["config"] == config]
        valid = [r["valid_accuracy"] for r in result if r["config"] == config]
        summary.append(dict(config=config, seeds="0-19", networks=len(values),
                            median_valid_accuracy=float(np.median(valid)), median_test_accuracy=float(np.median(values)),
                            min_test_accuracy=min(values)))
    return summary


def describe(summary, points):
    lines = [f"Part D test set ({points} points), used once. All 20 kept networks per method (seeds 0-19)."]
    lines += [f"{part_d.LABELS[r['config']]}: median test accuracy {r['median_test_accuracy']:.4f}, minimum "
              f"{r['min_test_accuracy']:.4f} (median validation accuracy {r['median_valid_accuracy']:.4f}, "
              f"{r['networks']} networks)" for r in summary]
    return lines


def report():
    existing = [str(p) for p in (OUTPUT, SUMMARY, REPORT) if p.exists()]
    if existing:
        sys.exit(f"the test set has already been evaluated: {', '.join(existing)} exists")
    commit = part_d.guard()
    part_b.check_committed(".")
    missing = [str(p) for p in REQUIRED if not p.exists()]
    if missing:
        sys.exit(f"the test set comes last; these outputs are missing: {', '.join(missing)}")
    rows = part_d_stats.load_rows()
    modules = part_d.load_part_d()
    weights = {(c, int(r["seed"])): part_d_movement.load_weights(c, int(r["seed"]), part_d.SOURCE_RUNS)
               for c in part_d.REPORTED for r in rows[c]}
    with np.load(common.ROOT / "moons_splits.npz") as data:
        test = data["X_test"], data["y_test"]
    result = evaluate(rows, weights, modules, test)
    summary = summarise(result)
    part_b.write_table(OUTPUT, result)
    part_b.write_table(SUMMARY, summary)
    lines = describe(summary, len(test[1])) + [f"Evaluated at commit {commit}."]
    common.write_new(REPORT, "\n".join(lines) + "\n")
    print("\n".join(lines))


def selftest():
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    modules = part_d.load_part_d()
    data = np.zeros((8, 2)), np.array([0, 0, 0, 0, 0, 0, 1, 1])
    constant = {k: np.zeros_like(v) for k, v in modules["step"].init_params(np.random.default_rng(999)).items()}
    constant["bo"] = np.array([1.0, -1.0])
    genome = np.zeros(part_d.INDIVIDUAL_SIZE)
    genome[-2:] = 1.0, -1.0
    rows = {c: part_d_stats.made_up_rows(c, [0.99] * 20) for c in part_d.REPORTED}
    weights = {(c, s): (dict(genome=genome) if part_d.CONFIGS[c]["method"] == "ea" else constant)
               for c in part_d.REPORTED for s in range(20)}
    weights["ea_step", 4] = dict(genome=-genome)
    summary = summarise(evaluate(rows, weights, modules, data))
    by = {s["config"]: s for s in summary}
    check(by["bp_step"]["median_test_accuracy"] == 0.75 and by["bp_frozen"]["min_test_accuracy"] == 0.75,
          "step and tanh networks on made-up data: median and minimum 0.75")
    check(by["ea_step"]["median_test_accuracy"] == 0.75 and by["ea_step"]["min_test_accuracy"] == 0.25,
          "one different EA network changes the minimum, not the median")
    describe(summary, len(data[1]))
    check(modules["step"].X_test is None and modules["ea"].X_test is None, "the project modules hold no test arrays")
    print("test-set script logic passed on made-up arrays; the test set was not evaluated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="report", choices=("report", "selftest"))
    {"report": report, "selftest": selftest}[parser.parse_args().command]()
