from experiments import common

import argparse
import csv
import inspect
import itertools
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np

STOPPING = dict(target_acc=0.99, max_cost=150_000, patience_cost=30_000, min_delta=1e-4)

BP_KEYS = ("batch_size", "lr", "momentum")
BP_VALUES = ((16, 32, 600), (0.03, 0.1, 0.3), (0.0, 0.9))
BP_START = (32, 0.1, 0.9)
BP_TABLE = [BP_START] + [row for row in itertools.product(*BP_VALUES) if row != BP_START]

EA_KEYS = ("pop_size", "init_scale", "tournament_size", "crossover_rate", "sigma_init", "n_elites")
EA_FIXED = dict(alpha=0.5, sigma_min=0.01)
EA_TABLE = [
    (50, 1.0, 3, 0.7, 0.3, 2),
    (30, 2.0, 5, 0.7, 1.0, 2),
    (30, 1.0, 5, 0.7, 1.0, 1),
    (30, 2.0, 2, 0.7, 0.1, 1),
    (30, 1.0, 5, 0.7, 0.3, 2),
    (50, 0.5, 2, 0.0, 0.1, 1),
    (100, 2.0, 3, 0.0, 0.3, 1),
    (50, 2.0, 5, 0.0, 0.1, 1),
    (50, 1.0, 3, 0.7, 0.3, 1),
    (50, 0.5, 5, 0.0, 1.0, 2),
    (100, 0.5, 2, 0.7, 0.3, 2),
    (100, 1.0, 3, 0.0, 0.1, 1),
    (100, 2.0, 5, 0.0, 1.0, 2),
    (30, 0.5, 2, 0.0, 0.3, 2),
    (100, 1.0, 3, 0.0, 1.0, 2),
    (30, 0.5, 3, 0.0, 0.1, 1),
    (100, 2.0, 2, 0.7, 0.1, 2),
    (50, 0.5, 2, 0.7, 1.0, 1),
]

CONFIGS = {
    "bp": {f"B{i:02d}": dict(zip(BP_KEYS, row)) for i, row in enumerate(BP_TABLE)},
    "ea": {f"E{i:02d}": dict(zip(EA_KEYS, row), **EA_FIXED) for i, row in enumerate(EA_TABLE)},
}
START = {"bp": "B00", "ea": "E00"}
ADOPTED = {"bp": "B06", "ea": "E04"}
EDGE_KEYS = {"bp": dict(zip(BP_KEYS[:2], BP_VALUES[:2])),
             "ea": {"pop_size": (30, 50, 100), "init_scale": (0.5, 1.0, 2.0),
                    "tournament_size": (2, 3, 5), "sigma_init": (0.1, 0.3, 1.0)}}

SCREEN_SEEDS = range(100, 110)
FINAL_SEEDS = range(110, 140)
OTHER_FINALISTS = 4
PILOT_MAX_SUCCESS_COST = 75_000
PILOT_MAX_GAP = 15_000
BOOTSTRAP_SEED = 100

SETTING_COLUMNS = [*BP_KEYS, *EA_KEYS, *EA_FIXED, *STOPPING]
LOG_COLUMNS = ["timestamp", "method", "stage", "config_id", "seed", "status", "error", *SETTING_COLUMNS,
               "hidn", "success", "cost_to_target", "cost_spent", "history_rows", "best_valid_acc",
               "kept_train_rmse", "stop_reason", "longest_gap", "wall_time_s", "workers",
               "python_version", "numpy_version", "git_commit"]
LOG = common.RESULTS / "tuning" / "tuning.csv"
SUMMARY = common.RESULTS / "tuning" / "tuning_summary.csv"
SOURCE_LOG = common.SOURCE_RESULTS / "tuning" / "tuning.csv"
RUNS = common.RESULTS / "tuning" / "runs"
PROTECTED = ("experiments", "project_mlp.py", "project_ea.py", "check_solution.py", "moons_splits.npz")


def run_path(method, stage, config_id, seed):
    return RUNS / f"{method}_stage{stage}_{config_id}_seed{seed}.npz"


def settings_of(method, config_id):
    return {**CONFIGS[method][config_id], **STOPPING}


def defaults_of(function):
    return {k: p.default for k, p in inspect.signature(function).parameters.items() if k != "seed"}


def check_explicit(method, function, settings):
    unset = set(defaults_of(function)) ^ set(settings)
    if unset:
        raise RuntimeError(f"{method}: these settings are not passed explicitly or do not exist: {sorted(unset)}")


def run_one(task):
    method, stage, config_id, seed = (task[k] for k in ("method", "stage", "config_id", "seed"))
    settings = settings_of(method, config_id)
    row = dict.fromkeys(LOG_COLUMNS, "")
    row.update(task, **settings, status="ok", python_version=platform.python_version(),
               numpy_version=np.__version__)
    started = time.perf_counter()
    try:
        if seed < 100:
            raise ValueError("tuning seeds start at 100")
        mlp, ea = common.load_project()
        module, function = (mlp, mlp.train) if method == "bp" else (ea, ea.run_ea)
        check_explicit(method, function, settings)
        from_defaults = stage == "freeze" and config_id == ADOPTED[method]
        if from_defaults and defaults_of(function) != settings:
            raise RuntimeError(f"{method}: the defaults differ from {config_id}: {defaults_of(function)}")
        row["hidn"] = module.HIDn
        if module.HIDn != 4:
            raise ValueError("tuning uses the 2-4-2 network")
        started = time.perf_counter()
        model, history = function(seed) if from_defaults else function(seed, **settings)
        row["wall_time_s"] = round(time.perf_counter() - started, 4)
        if method == "bp":
            step, weights, kept_rmse = 3, model, mlp.rmse(model, mlp.train_set)
        else:
            step = settings["pop_size"] - settings["n_elites"]
            weights, kept_rmse = dict(genome=model), ea.fitness(model, ea.train_set)
        row["kept_train_rmse"] = float(kept_rmse)
        row.update(common.analyse_history(history, step, **STOPPING))
        common.set_aside(run_path(method, stage, config_id, seed))
        np.savez_compressed(run_path(method, stage, config_id, seed), history=history, **weights)
    except Exception:
        row["status"] = "error"
        row["error"] = traceback.format_exc().strip().replace("\r", "").replace("\n", " | ")
        row["wall_time_s"] = round(time.perf_counter() - started, 4)
    row["timestamp"] = datetime.now().astimezone().isoformat(timespec="seconds")
    return row


def read_log(log=LOG):
    if not log.exists():
        return []
    with log.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def completed(stages, log=LOG):
    found = {}
    for row in read_log(log):
        if row["status"] != "ok" or row["stage"] not in stages:
            continue
        key = (row["method"], row["config_id"], int(row["seed"]))
        if key in found:
            raise RuntimeError(f"duplicate run in the log: {key}")
        for name, value in settings_of(row["method"], row["config_id"]).items():
            if float(row[name]) != float(value):
                raise RuntimeError(f"logged setting {name} of {key} differs from the current table")
        found[key] = row
    return found


def execute(stage, wanted, workers, resume=True):
    if common.has_git():
        dirty = common.git("status", "--porcelain", "--", *PROTECTED)
        if dirty:
            sys.exit(f"commit these files before running:\n{dirty}")
    else:
        common.check_hashes()
    commit = common.current_commit()
    done = completed({stage}) if resume else {}
    tasks = [dict(method=m, stage=stage, config_id=c, seed=s, workers=workers, git_commit=commit)
             for m, c, s in wanted if (m, c, s) not in done]
    print(f"stage {stage}: {len(tasks)} runs to do, {len(wanted) - len(tasks)} already logged", flush=True)
    if not tasks:
        return
    if not resume:
        common.refuse_existing(*(run_path(t["method"], stage, t["config_id"], t["seed"]) for t in tasks))
    RUNS.mkdir(parents=True, exist_ok=True)
    new_file = not LOG.exists()
    errors = 0
    with LOG.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS)
        if new_file:
            writer.writeheader()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_one, task) for task in tasks]
            for count, future in enumerate(as_completed(futures), 1):
                row = future.result()
                writer.writerow(row)
                handle.flush()
                errors += row["status"] != "ok"
                if count % 20 == 0 or count == len(tasks):
                    print(f"  {count}/{len(tasks)} done, {errors} errors", flush=True)
    if errors:
        sys.exit(f"{errors} runs raised an error; see {LOG}")


def gather(found, method, config_id, seeds):
    rows = [found.get((method, config_id, seed)) for seed in seeds]
    if any(row is None for row in rows):
        raise RuntimeError(f"{method} {config_id}: runs are missing for seeds {seeds}")
    return rows


def summarise(rows):
    success = np.array([int(r["success"]) for r in rows])
    spent = np.array([int(r["cost_spent"]) for r in rows])
    reached = spent[success == 1]
    return dict(runs=len(rows), successes=int(success.sum()), success_rate=float(success.mean()),
                ert=float(common.ert(spent, success)),
                median_cost_to_target=float(np.median(reached)) if len(reached) else np.inf,
                min_cost_to_target=int(reached.min()) if len(reached) else np.inf,
                max_cost_to_target=int(reached.max()) if len(reached) else np.inf,
                total_cost=int(spent.sum()),
                median_best_valid_acc=float(np.median([float(r["best_valid_acc"]) for r in rows])),
                median_kept_train_rmse=float(np.median([float(r["kept_train_rmse"]) for r in rows])))


def rank(method, found, config_ids, seeds):
    table = {c: summarise(gather(found, method, c, seeds)) for c in config_ids}

    def key(config_id):
        s = table[config_id]
        if s["successes"]:
            return (s["ert"], -s["success_rate"], s["median_cost_to_target"], 0.0, 0.0, config_id)
        return (np.inf, 0.0, np.inf, -s["median_best_valid_acc"], s["median_kept_train_rmse"], config_id)

    return [(c, table[c]) for c in sorted(table, key=key)]


def pilot_triggers():
    found = completed({"0"})
    triggers = []
    for method, config_id in START.items():
        rows = gather(found, method, config_id, SCREEN_SEEDS)
        s = summarise(rows)
        reached = [r for r in rows if int(r["success"])]
        gap = max((int(r["longest_gap"]) for r in reached), default=0)
        print(f"pilot {method} {config_id}: {s['successes']}/{s['runs']} successes, cost to target "
              f"{s['min_cost_to_target']}-{s['max_cost_to_target']}, median {s['median_cost_to_target']:g}, "
              f"ERT {s['ert']:.1f}, longest gap without progress in a success {gap}")
        if not reached:
            triggers.append(f"{method}: no run succeeds")
        if any(r["stop_reason"] == "budget" for r in rows):
            triggers.append(f"{method}: a run ends at the budget cap")
        if reached and s["max_cost_to_target"] > PILOT_MAX_SUCCESS_COST:
            triggers.append(f"{method}: a success needs more than {PILOT_MAX_SUCCESS_COST} units")
        if gap > PILOT_MAX_GAP:
            triggers.append(f"{method}: a success goes more than {PILOT_MAX_GAP} units without progress")
    print("pilot stop rule: " + ("; ".join(triggers) if triggers else "no trigger"))
    return triggers


def finalists(method, found):
    ordered = [c for c, _ in rank(method, found, CONFIGS[method], SCREEN_SEEDS)]
    return [START[method]] + [c for c in ordered if c != START[method]][:OTHER_FINALISTS]


def winner(method):
    chosen = finalists(method, completed({"0", "1"}))
    return rank(method, completed({"2"}), chosen, FINAL_SEEDS)[0][0]


def stage0(workers):
    execute("0", [(m, c, s) for m, c in START.items() for s in SCREEN_SEEDS], workers)
    if pilot_triggers():
        sys.exit(2)


def stage1(workers):
    if pilot_triggers():
        sys.exit(2)
    execute("1", [(m, c, s) for m in CONFIGS for c in CONFIGS[m] if c != START[m] for s in SCREEN_SEEDS],
            workers)


def stage2(workers):
    found = completed({"0", "1"})
    wanted = []
    for method in CONFIGS:
        chosen = finalists(method, found)
        print(f"finalists {method}: {', '.join(chosen)}")
        wanted += [(method, c, s) for c in chosen for s in FINAL_SEEDS]
    execute("2", wanted, workers)


def count_mismatches(stage, runs):
    mismatches = 0
    for method, config_id, seed, reference in runs:
        paths = (run_path(method, s, config_id, seed) for s in (reference, stage))
        with np.load(next(paths)) as first, np.load(next(paths)) as again:
            same = set(first.files) == set(again.files) and all(
                np.array_equal(first[k], again[k]) for k in first.files)
        mismatches += not same
        print(f"{stage} {method} {config_id} seed {seed} against stage {reference}: "
              f"{'identical' if same else 'DIFFERENT'}")
    return mismatches


def repro(workers):
    seed = FINAL_SEEDS[0]
    chosen = {method: winner(method) for method in CONFIGS}
    execute("repro", [(m, c, seed) for m, c in chosen.items()], workers)
    if count_mismatches("repro", [(m, c, seed, "2") for m, c in chosen.items()]):
        sys.exit(1)


def freeze(workers):
    for method, config_id in ADOPTED.items():
        if winner(method) != config_id:
            raise RuntimeError(f"{method}: the adopted setting {config_id} is not the logged winner")
    runs = [(m, c, FINAL_SEEDS[0], "2") for m, c in ADOPTED.items()]
    runs += [(m, c, SCREEN_SEEDS[0], "0") for m, c in START.items()]
    execute("freeze", [run[:3] for run in runs], workers, resume=False)
    if count_mismatches("freeze", runs):
        sys.exit(1)


def report(workers):
    if not common.has_git():
        common.check_hashes()
    common.refuse_existing(SUMMARY)
    screen, final = completed({"0", "1"}, SOURCE_LOG), completed({"2"}, SOURCE_LOG)
    output = []
    for method in CONFIGS:
        screening = rank(method, screen, CONFIGS[method], SCREEN_SEEDS)
        chosen = finalists(method, screen)
        decision = rank(method, final, chosen, FINAL_SEEDS)
        best = decision[0][0]
        for phase, ranking in (("screening", screening), ("final", decision)):
            for position, (config_id, summary) in enumerate(ranking, 1):
                row = dict(method=method, phase=phase, rank=position, config_id=config_id,
                           finalist=int(config_id in chosen), winner=int(phase == "final" and config_id == best),
                           **CONFIGS[method][config_id], **summary, ert_ci_low="", ert_ci_high="")
                if phase == "final":
                    rows = gather(final, method, config_id, FINAL_SEEDS)
                    row["ert_ci_low"], row["ert_ci_high"] = map(float, common.bootstrap_ert(
                        [int(r["cost_spent"]) for r in rows], [int(r["success"]) for r in rows], BOOTSTRAP_SEED))
                output.append(row)
        print(f"\n{method}: screening, seeds {SCREEN_SEEDS[0]}-{SCREEN_SEEDS[-1]}")
        for row in (r for r in output if r["method"] == method and r["phase"] == "screening"):
            print(f"  {row['rank']:2d} {row['config_id']}  {row['successes']:2d}/{row['runs']}  "
                  f"ERT {row['ert']:9.1f}  median {row['median_cost_to_target']:g}")
        print(f"{method}: final, seeds {FINAL_SEEDS[0]}-{FINAL_SEEDS[-1]}")
        for row in (r for r in output if r["method"] == method and r["phase"] == "final"):
            settings = " ".join(f"{k}={v:g}" for k, v in CONFIGS[method][row["config_id"]].items())
            print(f"  {row['rank']:2d} {row['config_id']}  {row['successes']:2d}/{row['runs']}  "
                  f"ERT {row['ert']:9.1f}  95% [{row['ert_ci_low']:.1f}, {row['ert_ci_high']:.1f}]  "
                  f"median {row['median_cost_to_target']:g}  {settings}")
        edges = [f"{k}={CONFIGS[method][best][k]:g}" for k, values in EDGE_KEYS[method].items()
                 if CONFIGS[method][best][k] in (min(values), max(values))]
        print(f"{method}: winner {best}; at the edge of a search range: {', '.join(edges) if edges else 'none'}")
    columns = list(dict.fromkeys(k for row in output for k in row))
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(output)
    print()
    for method in CONFIGS:
        rows = [r for r in read_log(SOURCE_LOG) if r["method"] == method]
        print(f"{method}: {len(rows)} logged runs, {sum(r['status'] != 'ok' for r in rows)} errors, "
              f"{sum(int(r['cost_spent'] or 0) for r in rows)} cost units, "
              f"{sum(float(r['wall_time_s']) for r in rows):.0f} s summed wall time")
    print(f"written: {SUMMARY}")


STAGES = {"0": stage0, "1": stage1, "2": stage2, "repro": repro, "freeze": freeze, "report": report}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    STAGES[arguments.stage](arguments.workers)
