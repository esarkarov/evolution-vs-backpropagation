from experiments import common

import csv

import numpy as np

from experiments.part_d import run as part_d

SOURCE = common.RESULTS / "part_b" / "part_b_test.csv"
OUTPUT = common.RESULTS / "part_d" / "part_d_test_reference.txt"


def reference(rows):
    lines = ["Part B saved test accuracies (200 points), seeds 0-19 only, quoted, not re-evaluated."]
    for method, label in (("bp", "Backpropagation, tanh"), ("ea", "EA, tanh")):
        values = [float(r["test_accuracy"]) for r in rows if r["method"] == method and int(r["seed"]) in part_d.OFFICIAL_SEEDS]
        lines.append(f"{label}: median test accuracy {np.median(values):.4f}, minimum {min(values):.4f} ({len(values)} networks)")
    return lines


def report():
    with open(SOURCE, newline="") as handle:
        lines = reference(list(csv.DictReader(handle)))
    common.write_new(OUTPUT, "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    report()
