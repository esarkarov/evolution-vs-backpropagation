from experiments import common

import argparse
import json
import platform
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments.part_b import run as part_b
from experiments.tuning import run as tune

HIDN = 2
INDIVIDUAL_SIZE = 12
OFFICIAL_SEEDS = range(30)
PILOT_SEEDS = range(100, 105)
RESTART_SEEDS = range(1000, 1300)
GROUP_SIZE = 10
CONFIGS = {
    "restart": dict(method="bp", kwargs={}, seeds=RESTART_SEEDS),
    "bp": dict(method="bp", kwargs={}, seeds=OFFICIAL_SEEDS),
    "ea1000": dict(method="ea", kwargs=dict(pop_size=1000), seeds=OFFICIAL_SEEDS),
    "ea200": dict(method="ea", kwargs=dict(pop_size=200), seeds=OFFICIAL_SEEDS),
    "ea30": dict(method="ea", kwargs={}, seeds=OFFICIAL_SEEDS),
}
PILOT_CONFIGS = ("bp", "ea30", "ea200", "ea1000")
RESTART_HISTORY_STEP = 1
BUDGET_WINDOW = 30_000
SIZE_LIMIT_MB = 50
LOG = common.RESULTS / "part_c" / "part_c.csv"
RUNS = common.RESULTS / "part_c" / "runs"
PILOT_LOG = common.RESULTS / "part_c" / "pilot" / "part_c_pilot.csv"
PILOT_RUNS = common.RESULTS / "part_c" / "pilot"
PILOT_REPORT = common.RESULTS / "part_c" / "pilot" / "part_c_pilot_report.txt"
SOURCE_LOG = common.SOURCE_RESULTS / "part_c" / "part_c.csv"
SOURCE_RUNS = common.SOURCE_RESULTS / "part_c" / "runs"
LOG_COLUMNS = ["timestamp", "stage", "config", "method", "seed", "status", "error", "settings", "success",
               "cost_to_target", "cost_spent", "history_rows", "history_saved_rows", "best_valid_acc",
               "kept_train_rmse", "stop_reason", "longest_gap", "wall_time_s", "file_bytes", "python_version",
               "numpy_version", "git_commit", "note"]


def load_part_c():
    mlp, ea = common.load_project()
    mlp.HIDn = ea.HIDn = HIDN
    ea.individual_size = INDIVIDUAL_SIZE
    size = ea.INn * ea.HIDn + ea.HIDn + ea.HIDn * ea.OUTn + ea.OUTn
    if size != INDIVIDUAL_SIZE or mlp.init_params(np.random.default_rng(0))["Wih"].shape != (2, 2):
        raise RuntimeError("the modules are not set up for the 2-2-2 network")
    return mlp, ea


def thin(history, step):
    thinned = history[::step]
    if (len(history) - 1) % step:
        thinned = np.vstack([thinned, history[-1]])
    return thinned


def run_path(folder, config, seed):
    return Path(folder) / f"{config}_seed{seed}.npz"


def make_task(stage, config, seed, folder, commit):
    spec = CONFIGS[config]
    step = RESTART_HISTORY_STEP if config == "restart" else 1
    return dict(stage=stage, config=config, method=spec["method"], seed=seed, kwargs=spec["kwargs"],
                history_step=step, folder=str(folder), git_commit=commit)


def run_one(task):
    row = dict(stage=task["stage"], config=task["config"], method=task["method"], seed=task["seed"], status="ok",
               python_version=platform.python_version(), numpy_version=np.__version__,
               git_commit=task["git_commit"])
    started = time.perf_counter()
    try:
        mlp, ea = load_part_c()
        module, function = (mlp, mlp.train) if task["method"] == "bp" else (ea, ea.run_ea)
        if module.HIDn != HIDN:
            raise ValueError("Part C uses the 2-2-2 network")
        settings = {**tune.defaults_of(function), **task["kwargs"]}
        row["settings"] = json.dumps(settings, sort_keys=True)
        started = time.perf_counter()
        model, history = function(task["seed"], **task["kwargs"])
        row["wall_time_s"] = round(time.perf_counter() - started, 6)
        if task["method"] == "bp":
            step, weights = 3, model
            kept_rmse, kept_acc = mlp.rmse(model, mlp.train_set), mlp.accuracy(model, mlp.valid_set)
        else:
            step, weights = settings["pop_size"] - settings["n_elites"], dict(genome=model)
            kept_rmse, kept_acc = ea.fitness(model, ea.train_set), ea.accuracy(model, ea.valid_set)
        row.update(common.analyse_history(history, step, **{k: settings[k] for k in part_b.STOPPING_KEYS}))
        if kept_acc != row["best_valid_acc"]:
            raise RuntimeError("the kept network does not have the accuracy recorded in the history")
        row["kept_train_rmse"] = float(kept_rmse)
        saved = thin(history, task["history_step"])
        path = run_path(task["folder"], task["config"], task["seed"])
        path.parent.mkdir(parents=True, exist_ok=True)
        common.set_aside(path)
        np.savez_compressed(path, history=saved, **weights, seed=task["seed"], history_step=task["history_step"],
                            history_rows_full=len(history), settings=row["settings"],
                            python_version=row["python_version"], numpy_version=row["numpy_version"],
                            git_commit=task["git_commit"])
        row["history_saved_rows"] = len(saved)
        row["file_bytes"] = path.stat().st_size
    except Exception:
        row["status"] = "error"
        row["error"] = traceback.format_exc().strip().replace("\r", "").replace("\n", " | ")
        row.setdefault("wall_time_s", round(time.perf_counter() - started, 6))
    row["timestamp"] = part_b.timestamp()
    return row


def completed(log, stage):
    found = {}
    for row in part_b.read_rows(log):
        if row["status"] != "ok" or row["stage"] != stage:
            continue
        key = (row["config"], int(row["seed"]))
        if key in found:
            raise RuntimeError(f"duplicate run in the log: {key}")
        found[key] = row
    return found


def execute(tasks, workers, log):
    stage = tasks[0]["stage"] if tasks else ""
    done = completed(log, stage)
    todo = [t for t in tasks if (t["config"], t["seed"]) not in done]
    print(f"{stage}: {len(todo)} runs to do, {len(tasks) - len(todo)} already logged", flush=True)
    for t in todo:
        part_b.append_row(log, LOG_COLUMNS, dict(timestamp=part_b.timestamp(), stage=t["stage"], config=t["config"],
                                                 method=t["method"], seed=t["seed"], status="queued",
                                                 git_commit=t["git_commit"]))
    errors = 0
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_one, t) for t in todo]
            for count, future in enumerate(as_completed(futures), 1):
                row = future.result()
                part_b.append_row(log, LOG_COLUMNS, row)
                errors += row["status"] != "ok"
                if count % 10 == 0 or count == len(todo):
                    print(f"  {count}/{len(todo)} done, {errors} errors", flush=True)
    return errors


def official_tasks(stage, configs, seeds, folder, commit):
    return [make_task(stage, c, s, folder, commit) for c in configs for s in seeds(c)]


def reproduces(config, seed, folder):
    mlp, ea = load_part_c()
    spec = CONFIGS[config]
    function = mlp.train if spec["method"] == "bp" else ea.run_ea
    model, history = function(seed, **spec["kwargs"])
    weights = model if spec["method"] == "bp" else dict(genome=model)
    with np.load(run_path(folder, config, seed)) as data:
        return bool(np.array_equal(data["history"], history)
                    and all(np.array_equal(data[k], weights[k]) for k in part_b.WEIGHT_KEYS[spec["method"]]))


def rose_late(history, window=BUDGET_WINDOW):
    earlier = history[history[:, 0] <= history[-1, 0] - window]
    return bool(history[-1, 2] > (earlier[-1, 2] if len(earlier) else -1.0))


def pilot_report(rows, folder, repro):
    lines = [f"Part C pilot: 2-2-2 network, tuning seeds {PILOT_SEEDS[0]}-{PILOT_SEEDS[-1]}, Part B settings, "
             f"{len(PILOT_SEEDS)} runs per configuration. Runs were executed in parallel, so wall times are rough.",
             "", "config  seed  success  cost_spent  steps  stop    best_valid  longest_gap  wall_s  file_kB"]
    per = {c: [r for r in rows if r["config"] == c] for c in PILOT_CONFIGS}
    for config in PILOT_CONFIGS:
        for r in sorted(per[config], key=lambda r: int(r["seed"])):
            lines.append(f"{config:<7} {r['seed']:>4}  {r['success']:>7}  {r['cost_spent']:>10}  "
                         f"{r['history_rows']:>5}  {r['stop_reason']:<7} {float(r['best_valid_acc']):>10.3f}  "
                         f"{r['longest_gap']:>11}  {float(r['wall_time_s']):>6.1f}  {int(r['file_bytes']) / 1024:>7.1f}")
    lines += ["", "Per configuration:"]
    for config in PILOT_CONFIGS:
        rs = per[config]
        reasons = {k: sum(r["stop_reason"] == k for r in rs) for k in ("target", "patience", "budget")}
        spent = sum(int(r["cost_spent"]) for r in rs)
        wall = sum(float(r["wall_time_s"]) for r in rs)
        lines.append(f"  {config}: {sum(r['success'] == '1' for r in rs)}/{len(rs)} reached the target; stops {reasons}; "
                     f"{1e6 * wall / spent:.0f} microseconds per cost unit; capped run "
                     f"(150,000 units) about {150_000 * wall / spent:.0f} s; mean file "
                     f"{np.mean([int(r['file_bytes']) for r in rs]) / 1024:.1f} kB")
    failed = [float(r["best_valid_acc"]) for r in rows if r["success"] == "0"]
    lines.append("  best validation accuracy of failed runs: "
                 + (", ".join(f"{a:.3f}" for a in sorted(failed)) if failed else "none failed"))
    late = []
    for r in per["ea1000"]:
        with np.load(run_path(folder, "ea1000", int(r["seed"]))) as data:
            late.append(r["stop_reason"] == "budget" and rose_late(data["history"]))
    flagged = sum(late)
    triggered = 2 * flagged > len(late)
    lines += ["", f"Population-1000 check: {flagged} of {len(late)} runs hit the budget cap while the best validation "
              f"accuracy rose within the last {BUDGET_WINDOW:,} units. More than half: {'YES, STOP AND ASK' if triggered else 'no'}."]
    counts = {"bp": len(CONFIGS["bp"]["seeds"]) + len(CONFIGS["restart"]["seeds"])}
    counts.update({c: len(OFFICIAL_SEEDS) for c in ("ea30", "ea200", "ea1000")})
    megabytes = sum(counts[c] * np.mean([int(r["file_bytes"]) for r in per[c]]) for c in counts) / 1e6
    lines.append(f"Projected size of the saved official runs with full histories: {megabytes:.0f} MB "
                 f"(limit {SIZE_LIMIT_MB} MB; above it, restart runs would be thinned to every 100th row).")
    lines.append("Reruns of seed " + f"{PILOT_SEEDS[0]} identical to the saved runs: "
                 + ", ".join(f"{c} {'yes' if ok else 'NO'}" for c, ok in repro.items()))
    return lines, triggered


def pilot(workers):
    commit = part_b.guard()
    tasks = official_tasks("pilot", PILOT_CONFIGS, lambda c: PILOT_SEEDS, PILOT_RUNS, commit)
    errors = execute(tasks, workers, PILOT_LOG)
    if errors:
        sys.exit(f"{errors} pilot runs raised an error; see {PILOT_LOG}. Run again to retry them.")
    rows = list(completed(PILOT_LOG, "pilot").values())
    if PILOT_REPORT.exists():
        print(PILOT_REPORT.read_text(encoding="utf-8"))
        return
    repro = {c: reproduces(c, PILOT_SEEDS[0], PILOT_RUNS) for c in PILOT_CONFIGS}
    for c, same in repro.items():
        part_b.append_row(PILOT_LOG, LOG_COLUMNS, dict(timestamp=part_b.timestamp(), stage="pilot_repro", config=c,
                                                      method=CONFIGS[c]["method"], seed=PILOT_SEEDS[0], status="ok",
                                                      git_commit=commit, note="identical" if same else "DIFFERENT"))
    lines, _ = pilot_report(rows, PILOT_RUNS, repro)
    common.write_new(PILOT_REPORT, "\n".join(lines) + "\n")
    print("\n".join(lines))


def main(workers):
    commit = part_b.guard()
    done = completed(PILOT_LOG, "pilot")
    if len(done) < len(PILOT_CONFIGS) * len(PILOT_SEEDS) or not PILOT_REPORT.exists():
        sys.exit("run the pilot first: python -m experiments.part_c.run pilot")
    tasks = official_tasks("main", CONFIGS, lambda c: CONFIGS[c]["seeds"], RUNS, commit)
    errors = execute(tasks, workers, LOG)
    if errors:
        sys.exit(f"{errors} runs raised an error; they are logged in {LOG}. Run again to retry the same seeds.")


def selftest():
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    mlp, ea = load_part_c()
    check(ea.individual_size == 12 and mlp.HIDn == ea.HIDn == 2, "HIDn = 2 and individual_size = 12 after import")
    check(mlp.init_params(np.random.default_rng(1))["Who"].shape == (2, 2), "the network is 2-2-2")
    check(mlp.X_test is None and ea.X_test is None, "the test arrays are removed")

    rng = np.random.default_rng(7)
    P = mlp.init_params(rng)
    X, T = mlp.X_train[:50], mlp.targets(mlp.y_train[:50])
    G = mlp.gradients(P, X, T)
    loss = lambda Q: np.mean((mlp.forward(Q, X)[1] - T) ** 2)
    errors = []
    for k in P:
        for index in np.ndindex(P[k].shape):
            up, down = ({a: b.copy() for a, b in P.items()} for _ in range(2))
            up[k][index] += 1e-6
            down[k][index] -= 1e-6
            errors.append(abs((loss(up) - loss(down)) / 2e-6 - G[k][index]))
    check(max(errors) < 1e-7, f"gradients match finite differences at HIDn = 2 (largest error {max(errors):.1e})")
    model, history = mlp.train(999, max_cost=30)
    check(model["Wih"].shape == (2, 2) and history[-1, 0] == 30, "train runs on the 2-2-2 network")
    genome, history = ea.run_ea(999, max_cost=100)
    check(genome.shape == (12,) and history[0, 0] == 30, "run_ea evolves genomes of 12 numbers")
    again, _ = ea.run_ea(999, max_cost=100)
    check(np.array_equal(genome, again), "the same seed gives the same genome")

    full = np.arange(30.0).reshape(10, 3)
    check(np.array_equal(thin(full, 4), full[[0, 4, 8, 9]]) and np.array_equal(thin(full, 1), full)
          and np.array_equal(thin(full[:9], 4), full[[0, 4, 8]]), "thinning keeps every step-th row and the last row")
    check(rose_late(np.array([(1, 0.5, 0.5), (40_000, 0.5, 0.5), (50_000, 0.5, 0.6)])) and
          not rose_late(np.array([(1, 0.5, 0.6), (40_000, 0.5, 0.6), (50_000, 0.5, 0.6)])), "late-rise check")

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        tiny = [dict(stage="test", config="bp", method="bp", seed=999, kwargs=dict(max_cost=30), history_step=3,
                     folder=str(folder / "runs"), git_commit="made-up"),
                dict(stage="test", config="ea30", method="ea", seed=999, kwargs=dict(max_cost=100), history_step=1,
                     folder=str(folder / "runs"), git_commit="made-up"),
                dict(stage="test", config="ea30", method="ea", seed=998, kwargs=dict(max_cost=100, pop_size=20),
                     history_step=1, folder=str(folder / "runs"), git_commit="made-up")]
        log = folder / "log.csv"
        check(execute(tiny[:2], 2, log) == 0, "two tiny runs execute in parallel without errors")
        rows = part_b.read_rows(log)
        check([r["status"] for r in rows].count("queued") == 2 and [r["status"] for r in rows].count("ok") == 2,
              "queued and finished rows are logged")
        ok = {r["config"]: r for r in rows if r["status"] == "ok"}
        check(ok["bp"]["history_saved_rows"] == "4" and ok["bp"]["history_rows"] == "10", "thinned history saved")
        with np.load(run_path(folder / "runs", "bp", 999)) as data:
            check(int(data["history_rows_full"]) == 10 and data["Wih"].shape == (2, 2), "saved file holds weights")
        check(execute(tiny[:2], 2, log) == 0 and len(part_b.read_rows(log)) == 4, "a rerun skips logged runs")
        bad = dict(tiny[2], kwargs=dict(not_a_setting=1))
        check(execute([bad], 1, log) == 1 and part_b.read_rows(log)[-1]["status"] == "error", "errors are logged")
    print("part C plumbing passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("pilot", "main", "selftest"))
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.command == "selftest":
        selftest()
    else:
        {"pilot": pilot, "main": main}[arguments.command](arguments.workers)
