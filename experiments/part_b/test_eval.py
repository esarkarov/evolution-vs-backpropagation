from experiments import common

import argparse
import sys

import numpy as np

from experiments.part_b import figures
from experiments.part_b import run as part_b
from experiments.part_b import stats
from experiments.part_b import timing

OUTPUT = common.RESULTS / "part_b" / "part_b_test.csv"
SUMMARY = common.RESULTS / "part_b" / "part_b_test_summary.csv"
REPORT = common.RESULTS / "part_b" / "part_b_test_report.txt"
REQUIRED = (stats.REPORT, timing.REPORT, figures.CHOSEN,
            *(figures.FIGURES / f"{name}.pdf" for name in (figures.ECDF, figures.SECONDARY, figures.BOUNDARIES)))


def evaluate(runs, modules, data):
    mlp, ea = modules
    rows = []
    for method in part_b.METHODS:
        for run in runs[method]:
            accuracy = (mlp.accuracy(run["weights"], data) if method == "bp"
                        else ea.accuracy(run["weights"]["genome"], data))
            rows.append(dict(method=method, seed=run["seed"],
                             reached_target=int(np.isfinite(stats.cost_to_target(run["history"], stats.TARGET))),
                             valid_accuracy=float(run["history"][-1, 2]), test_points=len(data[1]),
                             test_accuracy=float(accuracy)))
    return rows


def summarise(rows):
    summary = []
    for method in part_b.METHODS:
        values = [r["test_accuracy"] for r in rows if r["method"] == method]
        summary.append(dict(method=method, seeds="0-29", networks=len(values),
                            median_test_accuracy=stats.median_quartiles(values)[0],
                            min_test_accuracy=min(values)))
    return summary


def describe(summary, points):
    lines = [f"Part B test set ({points} points), used once. All 30 kept networks per method (seeds 0-29)."]
    lines += [f"{part_b.NAMES[r['method']]}: median test accuracy {r['median_test_accuracy']:.4f}, minimum "
              f"{r['min_test_accuracy']:.4f}" for r in summary]
    return lines


def report():
    existing = [str(p) for p in (OUTPUT, SUMMARY, REPORT) if p.exists()]
    if existing:
        sys.exit(f"the test set has already been evaluated: {', '.join(existing)} exists")
    commit = part_b.guard()
    part_b.check_committed(".")
    missing = [str(p) for p in REQUIRED if not p.exists()]
    if missing:
        sys.exit(f"the test set comes last; these outputs are missing: {', '.join(missing)}")
    runs = part_b.load_runs()
    modules = common.load_project()
    with np.load(common.ROOT / "moons_splits.npz") as data:
        test = data["X_test"], data["y_test"]
    rows = evaluate(runs, modules, test)
    summary = summarise(rows)
    part_b.write_table(OUTPUT, rows)
    part_b.write_table(SUMMARY, summary)
    lines = describe(summary, len(test[1])) + [f"Evaluated at commit {commit}."]
    common.write_new(REPORT, "\n".join(lines) + "\n")
    print("\n".join(lines))


def selftest():
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    modules = common.load_project()
    mlp, ea = modules
    data = np.zeros((8, 2)), np.array([0, 0, 0, 0, 0, 0, 1, 1])
    constant = {k: np.zeros_like(v) for k, v in mlp.init_params(np.random.default_rng(999)).items()}
    constant["bo"] = np.array([1.0, -1.0])
    genome = np.zeros(ea.individual_size)
    genome[-2:] = 1.0, -1.0
    history = np.array([(3.0, 0.5, 0.99)])
    runs = {m: [dict(seed=s, history=history, weights=w) for s in part_b.SEEDS]
            for m, w in (("bp", constant), ("ea", dict(genome=genome)))}
    wrong = dict(genome=-genome)
    runs["ea"][4] = dict(seed=4, history=history, weights=wrong)
    summary = summarise(evaluate(runs, modules, data))
    check(summary[0]["median_test_accuracy"] == 0.75 and summary[0]["min_test_accuracy"] == 0.75,
          "backpropagation networks on made-up data: median and minimum 0.75")
    check(summary[1]["median_test_accuracy"] == 0.75 and summary[1]["min_test_accuracy"] == 0.25,
          "one different EA network changes the minimum, not the median")
    describe(summary, len(data[1]))
    check(common.load_project()[0].X_test is None, "the project modules hold no test arrays")
    print("test-set script logic passed on made-up arrays; the test set was not evaluated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="report", choices=("report", "selftest"))
    {"report": report, "selftest": selftest}[parser.parse_args().command]()
