from experiments import common

import csv
import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime

import numpy as np

from experiments.tuning import run as tune

TAG = common.FROZEN_TAG
PINNED = tuple(common.FROZEN_SHA256)
METHODS = ("bp", "ea")
NAMES = {"bp": "Backpropagation", "ea": "EA"}
SEEDS = range(30)
WEIGHT_KEYS = {"bp": ("Wih", "bh", "Who", "bo"), "ea": ("genome",)}
STOPPING_KEYS = ("target_acc", "max_cost", "patience_cost", "min_delta")
LOG = common.RESULTS / "part_b" / "part_b.csv"
RUNS = common.RESULTS / "part_b" / "runs"
SOURCE_LOG = common.SOURCE_RESULTS / "part_b" / "part_b.csv"
SOURCE_RUNS = common.SOURCE_RESULTS / "part_b" / "runs"
LOG_COLUMNS = ["timestamp", "method", "seed", "status", "error", "settings", "success", "cost_to_target",
               "cost_spent", "history_rows", "best_valid_acc", "kept_train_rmse", "stop_reason",
               "longest_gap", "wall_time_s", "python_version", "numpy_version", "git_commit"]


def check_frozen():
    if not common.has_git():
        common.check_hashes()
        return
    changed = [name for name in PINNED
               if common.git("hash-object", f"--path={name}", name) != common.git("rev-parse", f"{TAG}:{name}")]
    if changed:
        sys.exit(f"these files differ from {TAG}: {', '.join(changed)}")


def check_committed(*paths):
    if not common.has_git():
        return
    dirty = common.git("status", "--porcelain", "--", *paths)
    if dirty:
        sys.exit(f"commit these files before running:\n{dirty}")


def guard():
    check_frozen()
    check_committed("experiments", *PINNED)
    return common.current_commit()


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def append_row(path, columns, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    cut = False
    if not new:
        with path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            cut = handle.read(1) != b"\n"
    with path.open("a", newline="", encoding="utf-8") as handle:
        if cut:
            handle.write("\n")
        writer = csv.DictWriter(handle, fieldnames=columns, restval="")
        if new:
            writer.writeheader()
        writer.writerow(row)


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if None not in row and None not in row.values()]


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_path(method, seed, runs=RUNS):
    return runs / f"{method}_seed{seed}.npz"


def completed(log=LOG):
    found = {}
    for row in read_rows(log):
        if row["status"] != "ok":
            continue
        key = (row["method"], int(row["seed"]))
        if key in found:
            raise RuntimeError(f"duplicate run in the log: {key}")
        found[key] = row
    return found


def run_one(method, seed, commit):
    row = dict(method=method, seed=seed, status="ok", python_version=platform.python_version(),
               numpy_version=np.__version__, git_commit=commit)
    started = time.perf_counter()
    try:
        mlp, ea = common.load_project()
        module, function = (mlp, mlp.train) if method == "bp" else (ea, ea.run_ea)
        if module.HIDn != 4:
            raise ValueError("Part B uses the 2-4-2 network")
        settings = tune.defaults_of(function)
        row["settings"] = json.dumps(settings, sort_keys=True)
        started = time.perf_counter()
        model, history = function(seed)
        row["wall_time_s"] = round(time.perf_counter() - started, 6)
        if method == "bp":
            step, weights = 3, model
            kept_rmse, kept_acc = mlp.rmse(model, mlp.train_set), mlp.accuracy(model, mlp.valid_set)
        else:
            step, weights = settings["pop_size"] - settings["n_elites"], dict(genome=model)
            kept_rmse, kept_acc = ea.fitness(model, ea.train_set), ea.accuracy(model, ea.valid_set)
        row.update(common.analyse_history(history, step, **{k: settings[k] for k in STOPPING_KEYS}))
        if kept_acc != row["best_valid_acc"]:
            raise RuntimeError("the kept network does not have the accuracy recorded in the history")
        row["kept_train_rmse"] = float(kept_rmse)
        RUNS.mkdir(parents=True, exist_ok=True)
        common.set_aside(run_path(method, seed))
        np.savez_compressed(run_path(method, seed), history=history, **weights, seed=seed,
                            settings=row["settings"], python_version=row["python_version"],
                            numpy_version=row["numpy_version"], git_commit=commit)
    except Exception:
        row["status"] = "error"
        row["error"] = traceback.format_exc().strip().replace("\r", "").replace("\n", " | ")
        row.setdefault("wall_time_s", round(time.perf_counter() - started, 6))
    row["timestamp"] = timestamp()
    return row


def load_runs():
    done = completed(SOURCE_LOG)
    missing = [(m, s) for m in METHODS for s in SEEDS if (m, s) not in done]
    if missing:
        sys.exit(f"main runs are missing from {SOURCE_LOG}: {missing}")
    runs = {}
    for method in METHODS:
        runs[method] = []
        for seed in SEEDS:
            row = done[method, seed]
            with np.load(run_path(method, seed, SOURCE_RUNS)) as data:
                history = data["history"]
                weights = {k: data[k] for k in WEIGHT_KEYS[method]}
            if len(history) != int(row["history_rows"]) or int(history[-1, 0]) != int(row["cost_spent"]):
                raise RuntimeError(f"saved history of {method} seed {seed} does not match the log")
            runs[method].append(dict(seed=seed, history=history, weights=weights, row=row))
    return runs


def main():
    commit = guard()
    done = completed()
    todo = [(m, s) for s in SEEDS for m in METHODS if (m, s) not in done]
    print(f"{len(todo)} runs to do, {len(done)} already logged")
    errors = 0
    for count, (method, seed) in enumerate(todo, 1):
        append_row(LOG, LOG_COLUMNS, dict(timestamp=timestamp(), method=method, seed=seed, status="start",
                                          git_commit=commit))
        row = run_one(method, seed, commit)
        append_row(LOG, LOG_COLUMNS, row)
        errors += row["status"] != "ok"
        if count % 10 == 0 or count == len(todo):
            print(f"  {count}/{len(todo)} done, {errors} errors", flush=True)
    if errors:
        sys.exit(f"{errors} runs raised an error; they are logged in {LOG}. Run again to retry the same seeds.")


if __name__ == "__main__":
    main()
