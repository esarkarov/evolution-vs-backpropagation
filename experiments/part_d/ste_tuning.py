from experiments import common

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

from experiments.part_b import run as part_b
from experiments.part_d import run as part_d

LEARNING_RATES = (0.03, 0.1, 0.3)
SEEDS = range(100, 110)
BASE = dict(method="bp", module="step", variant="ste", role="bonus")
LOG = common.RESULTS / "part_d" / "ste_tuning" / "part_d_ste_tuning.csv"
RUNS = common.RESULTS / "part_d" / "ste_tuning"
SUMMARY = part_d.STE_TUNING_SUMMARY
REPORT = common.RESULTS / "part_d" / "ste_tuning" / "part_d_ste_tuning_report.txt"


def config_name(lr):
    return f"ste_lr{lr}"


def tasks(folder, commit, lrs=LEARNING_RATES, seeds=SEEDS, extra=None):
    return [part_d.make_task("ste_tuning", config_name(lr), s, folder, commit, dict(lr=lr, **(extra or {})), spec=BASE)
            for lr in lrs for s in seeds]


def median_of(values):
    ordered = np.sort(np.asarray(values, float))
    middle = len(ordered) // 2
    return float((ordered[middle - 1] + ordered[middle]) / 2) if len(ordered) % 2 == 0 else float(ordered[middle])


def summarise(rows_by_lr):
    summary = []
    for lr, rows in rows_by_lr.items():
        accuracy = [float(r["best_valid_acc"]) for r in rows]
        summary.append(dict(lr=lr, seeds=f"{SEEDS[0]}-{SEEDS[-1]}", runs=len(rows),
                            median_best_valid_acc=round(median_of(accuracy), 10), min_best_valid_acc=min(accuracy),
                            max_best_valid_acc=max(accuracy), reached_target=sum(r["success"] == "1" for r in rows),
                            stops_patience=sum(r["stop_reason"] == "patience" for r in rows),
                            stops_budget=sum(r["stop_reason"] == "budget" for r in rows), selected=0))
    best = min(summary, key=lambda s: (-s["median_best_valid_acc"], s["lr"]))
    best["selected"] = 1
    return summary


def describe(summary):
    lines = ["Straight-through estimator (bonus): learning rate tuning, step network 2-4-2, tuning seeds 100-109, "
             "10 runs per learning rate, all other settings as in Part B. Only validation data is used.",
             "Rule fixed in advance: highest median best validation accuracy; ties go to the lower learning rate.", ""]
    for s in summary:
        lines.append(f"  lr {s['lr']}: median best validation accuracy {s['median_best_valid_acc']:.4f}, minimum "
                     f"{s['min_best_valid_acc']:.3f}, maximum {s['max_best_valid_acc']:.3f}; reached target "
                     f"{s['reached_target']}/{s['runs']}; stops: {s['stops_patience']} patience, {s['stops_budget']} budget")
    chosen = next(s for s in summary if s["selected"])
    lines += ["", f"Selected learning rate: {chosen['lr']}" + (" (the default)" if chosen["lr"] == part_d.DEFAULT_STE_LR else
                                                                 f" (default {part_d.DEFAULT_STE_LR})")]
    return lines


def report(workers):
    common.refuse_existing(SUMMARY, REPORT)
    commit = part_d.guard()
    errors = part_d.execute(tasks(RUNS, commit), workers, LOG)
    if errors:
        sys.exit(f"{errors} runs raised an error; see {LOG}. Run again to retry them.")
    done = part_d.completed(LOG, "ste_tuning")
    rows = {lr: [done[config_name(lr), s] for s in SEEDS] for lr in LEARNING_RATES}
    summary = summarise(rows)
    part_b.write_table(SUMMARY, summary)
    lines = describe(summary) + ["", f"Tuned at commit {commit}."]
    common.write_new(REPORT, "\n".join(lines) + "\n")
    print("\n".join(lines))


def selftest():
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    made = lambda accuracies: [dict(best_valid_acc=str(a), success="0", stop_reason="patience") for a in accuracies]
    summary = summarise({0.03: made([0.80] * 10), 0.1: made([0.90] * 10), 0.3: made([0.85] * 5 + [0.95] * 5)})
    check(median_of([1, 2, 3, 4]) == 2.5 and median_of([1, 2, 3]) == 2, "median of 10 averages the 5th and 6th values")
    check([s["median_best_valid_acc"] for s in summary] == [0.80, 0.90, 0.90] and [s["selected"] for s in summary] == [0, 1, 0],
          "a tie in the median goes to the lower learning rate")
    summary = summarise({0.03: made([0.7] * 10), 0.1: made([0.8] * 10), 0.3: made([0.9] * 10)})
    check([s["selected"] for s in summary] == [0, 0, 1], "the highest median wins")
    summary = summarise({0.03: made([0.9] * 10), 0.1: made([0.9] * 10), 0.3: made([0.9] * 10)})
    check([s["selected"] for s in summary] == [1, 0, 0], "equal medians everywhere select the lowest learning rate")
    check(len(describe(summary)) > 5 and summary[0]["seeds"] == "100-109", "the report text states the seeds")

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        log = folder / "log.csv"
        small = tasks(folder / "runs", "made-up", lrs=(0.03, 0.3), seeds=(998, 999), extra=dict(max_cost=60))
        check(len(small) == 4 and {t["config"] for t in small} == {"ste_lr0.03", "ste_lr0.3"}, "one task per learning rate and seed")
        check(part_d.execute(small, 2, log) == 0, "tiny runs execute without errors")
        rows = part_b.read_rows(log)
        settings = [r["settings"] for r in rows if r["status"] == "ok"]
        check(all('"variant": "ste"' in s for s in settings) and any('"lr": 0.03' in s for s in settings)
              and any('"lr": 0.3' in s for s in settings), "every run is logged with the straight-through variant and its learning rate")
        path = folder / "summary.csv"
        part_b.write_table(path, summarise({0.03: made([0.8] * 10), 0.3: made([0.9] * 10)}))
        check(part_d.selected_ste_lr(path) == 0.3, "the selected learning rate is read back from the summary")
    print("part D straight-through tuning passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="report", choices=("report", "selftest"))
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    selftest() if arguments.command == "selftest" else report(arguments.workers)
