from experiments import common

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments.part_b import run as part_b
from experiments.part_d import variants
from experiments.tuning import run as tune

HIDN = 4
INDIVIDUAL_SIZE = 22
OFFICIAL_SEEDS = range(20)
PILOT_SEEDS = range(100, 105)
CONFIGS = {
    "bp_step": dict(method="bp", module="step", variant="true", role="main"),
    "ea_step": dict(method="ea", module="ea", variant="true", role="main"),
    "bp_frozen": dict(method="bp", module="tanh", variant="frozen", role="diagnostic"),
    "bp_ste": dict(method="bp", module="step", variant="ste", role="bonus"),
    "bp_ste_tuned": dict(method="bp", module="step", variant="ste", role="bonus"),
}
REPORTED = ("bp_step", "ea_step", "bp_frozen", "bp_ste")
IDENTICAL_FIELDS = ("success", "cost_to_target", "cost_spent", "history_rows", "best_valid_acc", "kept_train_rmse",
                    "stop_reason", "longest_gap", "hidden_unchanged")
PILOT_CONFIGS = ("bp_step", "ea_step", "bp_frozen", "bp_ste")
DEFAULT_STE_LR = 0.3
LABELS = dict(bp_step="Backpropagation, step, true derivative", ea_step="EA, step",
              bp_frozen="Backpropagation, tanh, hidden layer frozen (diagnostic)",
              bp_ste="Backpropagation, step, straight-through (bonus)",
              bp_ste_tuned="Backpropagation, step, straight-through, tuned learning rate (bonus)")
LOG = common.RESULTS / "part_d" / "part_d.csv"
RUNS = common.RESULTS / "part_d" / "runs"
PILOT_LOG = common.RESULTS / "part_d" / "pilot" / "part_d_pilot.csv"
PILOT_RUNS = common.RESULTS / "part_d" / "pilot"
PILOT_REPORT = common.RESULTS / "part_d" / "pilot" / "part_d_pilot_report.txt"
SOURCE_LOG = common.SOURCE_RESULTS / "part_d" / "part_d.csv"
SOURCE_RUNS = common.SOURCE_RESULTS / "part_d" / "runs"
STE_TUNING_SUMMARY = common.RESULTS / "part_d" / "ste_tuning" / "part_d_ste_tuning_summary.csv"
SOURCE_STE_TUNING_SUMMARY = common.SOURCE_RESULTS / "part_d" / "ste_tuning" / "part_d_ste_tuning_summary.csv"
LOG_COLUMNS = ["timestamp", "stage", "config", "method", "seed", "status", "error", "settings", "success",
               "cost_to_target", "cost_spent", "history_rows", "best_valid_acc", "kept_train_rmse", "stop_reason",
               "longest_gap", "hidden_unchanged", "wall_time_s", "file_bytes", "python_version", "numpy_version",
               "git_commit", "note"]
COPY_TAG = "part-d-copies-frozen"
STEP_LINE = "step = lambda z: np.where(z > 0, 1.0, -1.0)\n"
TOPOLOGY = "INn, HIDn, OUTn = 2, 4, 2   # topology: 2-4-2 for Parts A and B; set HIDn = 2 for Part C\n"
SIZE = "individual_size = INn*HIDn + HIDn + HIDn*OUTn + OUTn   # one gene per weight and bias\n"
COPIES = {
    "project_mlp_step.py": dict(
        original="project_mlp.py",
        sha256="4b8ca6deeedce72bcad4695a7b6d6dc22afd83845d84cf0f01974799b6c507c6",
        edits=((TOPOLOGY, TOPOLOGY + "\n" + STEP_LINE + "step_derivative = lambda z: np.zeros_like(z)\n"),
               ('H = np.tanh(X @ P["Wih"] + P["bh"])          # (n, HIDn)',
                'H = step(X @ P["Wih"] + P["bh"])          # (n, HIDn)'),
               ('    delta_h = (delta_o @ P["Who"].T) * (1 - H ** 2)\n',
                '    delta_h = (delta_o @ P["Who"].T) * step_derivative(X @ P["Wih"] + P["bh"])\n'))),
    "project_ea_step.py": dict(
        original="project_ea.py",
        sha256="a042d049d43b10ae91ae16c5518b7c1484e1179ed75a6ab93bc95bcfb2a56450",
        edits=((SIZE, SIZE + "\n" + STEP_LINE),
               ("np.tanh(np.tanh(X @ Wih + bh) @ Who + bo)", "np.tanh(step(X @ Wih + bh) @ Who + bo)"))),
}


def normalised(path):
    return Path(path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def derive(text, edits):
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"expected exactly one occurrence of {old!r}")
        text = text.replace(old, new)
    return text


def copy_problems(copy_texts=None):
    problems = []
    for name, spec in COPIES.items():
        text = copy_texts[name] if copy_texts else normalised(common.ROOT / name)
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != spec["sha256"]:
            problems.append(f"{name}: SHA-256 differs from the recorded value")
        if derive(normalised(common.ROOT / spec["original"]), spec["edits"]) != text:
            problems.append(f"{name}: differs from {spec['original']} by more than the allowed substitutions")
    return problems


def check_copies():
    problems = copy_problems()
    if common.has_git():
        for name in COPIES:
            try:
                tagged = common.git("rev-parse", f"{COPY_TAG}:{name}")
            except Exception:
                problems.append(f"{name}: tag {COPY_TAG} is missing")
                continue
            if common.git("hash-object", f"--path={name}", name) != tagged:
                problems.append(f"{name}: differs from {COPY_TAG}")
        part_b.check_committed(*COPIES)
    if problems:
        sys.exit("the step copies are not as frozen:\n  " + "\n  ".join(problems))


def guard():
    commit = part_b.guard()
    check_copies()
    return commit


def load_part_d():
    tanh_mlp, _ = common.load_project()
    previous = os.getcwd()
    os.chdir(common.ROOT)
    try:
        import project_ea_step
        import project_mlp_step
    finally:
        os.chdir(previous)
    for module in (project_mlp_step, project_ea_step):
        module.d = module.X_test = module.y_test = module.test_set = None
    if project_mlp_step.HIDn != HIDN or project_ea_step.HIDn != HIDN or project_ea_step.individual_size != INDIVIDUAL_SIZE:
        raise RuntimeError("the step modules are not 2-4-2")
    return dict(tanh=tanh_mlp, step=project_mlp_step, ea=project_ea_step)


def run_path(folder, config, seed):
    return Path(folder) / f"{config}_seed{seed}.npz"


def make_task(stage, config, seed, folder, commit, kwargs=None, spec=None):
    spec = spec or CONFIGS[config]
    return dict(stage=stage, config=config, method=spec["method"], seed=seed, kwargs=kwargs or {},
                folder=str(folder), git_commit=commit, spec=spec)


def selected_ste_lr(path=None):
    path = path or SOURCE_STE_TUNING_SUMMARY
    chosen = [r for r in part_b.read_rows(path) if r["selected"] == "1"]
    if len(chosen) != 1:
        sys.exit(f"run the straight-through tuning first: python -m experiments.part_d.ste_tuning ({path})")
    return float(chosen[0]["lr"])


def prepare(spec, modules):
    module = modules[spec["module"]]
    variants.apply(module, spec["variant"])
    return module, (module.train if spec["method"] == "bp" else module.run_ea)


def run_one(task):
    row = dict(stage=task["stage"], config=task["config"], method=task["method"], seed=task["seed"], status="ok",
               python_version=platform.python_version(), numpy_version=np.__version__, git_commit=task["git_commit"])
    started = time.perf_counter()
    try:
        modules = load_part_d()
        spec = task["spec"]
        module, function = prepare(spec, modules)
        settings = {**tune.defaults_of(function), **task["kwargs"], "variant": spec["variant"], "network": spec["module"]}
        row["settings"] = json.dumps(settings, sort_keys=True)
        started = time.perf_counter()
        model, history = function(task["seed"], **task["kwargs"])
        row["wall_time_s"] = round(time.perf_counter() - started, 6)
        if task["method"] == "bp":
            step, weights = 3, model
            kept_rmse, kept_acc = module.rmse(model, module.train_set), module.accuracy(model, module.valid_set)
            start = module.init_params(np.random.default_rng(task["seed"]))
            row["hidden_unchanged"] = int(all(np.array_equal(model[k], start[k]) for k in ("Wih", "bh")))
        else:
            step, weights = settings["pop_size"] - settings["n_elites"], dict(genome=model)
            kept_rmse, kept_acc = module.fitness(model, module.train_set), module.accuracy(model, module.valid_set)
        row.update(common.analyse_history(history, step, **{k: settings[k] for k in part_b.STOPPING_KEYS}))
        if kept_acc != row["best_valid_acc"]:
            raise RuntimeError("the kept network does not have the accuracy recorded in the history")
        row["kept_train_rmse"] = float(kept_rmse)
        path = run_path(task["folder"], task["config"], task["seed"])
        path.parent.mkdir(parents=True, exist_ok=True)
        common.set_aside(path)
        np.savez_compressed(path, history=history, **weights, seed=task["seed"], settings=row["settings"],
                            python_version=row["python_version"], numpy_version=row["numpy_version"],
                            git_commit=task["git_commit"])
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


def all_tasks(stage, seeds, folder, commit, configs=PILOT_CONFIGS, tuned_lr=None):
    kwargs = lambda c: dict(lr=tuned_lr) if c == "bp_ste_tuned" else {}
    return [make_task(stage, c, s, folder, commit, kwargs(c)) for c in configs for s in seeds]


def tuned_differences(rows, folder, seeds=OFFICIAL_SEEDS):
    differences = []
    for seed in seeds:
        a, b = rows["bp_ste", seed], rows["bp_ste_tuned", seed]
        differences += [(seed, k) for k in IDENTICAL_FIELDS if a[k] != b[k]]
        with np.load(run_path(folder, "bp_ste", seed)) as x, np.load(run_path(folder, "bp_ste_tuned", seed)) as y:
            if not (np.array_equal(x["history"], y["history"]) and all(np.array_equal(x[k], y[k]) for k in ("Wih", "bh", "Who", "bo"))):
                differences.append((seed, "history or weights"))
    return differences


def require_identical_ste(rows, folder):
    if selected_ste_lr() != DEFAULT_STE_LR:
        sys.exit("the tuned learning rate differs from the default, so bp_ste and bp_ste_tuned are different sets of runs")
    keyed = {(c, int(r["seed"])): r for c in ("bp_ste", "bp_ste_tuned") for r in rows[c]}
    differences = tuned_differences(keyed, folder)
    if differences:
        sys.exit(f"bp_ste and bp_ste_tuned differ: {differences}")


def reproduces(config, seed, folder):
    module, function = prepare(CONFIGS[config], load_part_d())
    model, history = function(seed)
    weights = model if CONFIGS[config]["method"] == "bp" else dict(genome=model)
    with np.load(run_path(folder, config, seed)) as data:
        return bool(np.array_equal(data["history"], history)
                    and all(np.array_equal(data[k], weights[k]) for k in weights))


def pilot_report(rows, folder, repro, movement_summary):
    seeds = f"{PILOT_SEEDS[0]}-{PILOT_SEEDS[-1]}"
    lines = [f"Part D pilot: step network 2-4-2, tuning seeds {seeds}, Part B settings, {len(PILOT_SEEDS)} runs per "
             "configuration, plumbing only. Runs were executed in parallel, so wall times are rough. "
             "Nothing here is an official result.", "",
             "config      seed  success  cost_spent  steps  stop    best_valid  hidden_unchanged  wall_s  file_kB"]
    per = {c: sorted([r for r in rows if r["config"] == c], key=lambda r: int(r["seed"])) for c in PILOT_CONFIGS}
    for config in PILOT_CONFIGS:
        for r in per[config]:
            lines.append(f"{config:<10} {r['seed']:>5}  {r['success']:>7}  {r['cost_spent']:>10}  {r['history_rows']:>5}  "
                         f"{r['stop_reason']:<7} {float(r['best_valid_acc']):>10.3f}  {r['hidden_unchanged'] or 'n/a':>16}  "
                         f"{float(r['wall_time_s']):>6.1f}  {int(r['file_bytes']) / 1024:>7.1f}")
    lines += ["", "Per configuration:"]
    total_bytes = 0
    for config in PILOT_CONFIGS:
        rs = per[config]
        reasons = {k: sum(r["stop_reason"] == k for r in rs) for k in ("target", "patience", "budget")}
        spent = sum(int(r["cost_spent"]) for r in rs)
        wall = sum(float(r["wall_time_s"]) for r in rs)
        mean_bytes = np.mean([int(r["file_bytes"]) for r in rs])
        total_bytes += len(OFFICIAL_SEEDS) * mean_bytes
        accs = sorted(float(r["best_valid_acc"]) for r in rs)
        lines.append(f"  {config}: {sum(r['success'] == '1' for r in rs)}/{len(rs)} reached the target; stops {reasons}; "
                     f"best validation accuracy {', '.join(f'{a:.3f}' for a in accs)}; {1e6 * wall / spent:.0f} microseconds "
                     f"per cost unit; capped run (150,000 units) about {150_000 * wall / spent:.0f} s")
    lines += ["", f"Projected size of the 80 saved official runs: {total_bytes / 1e6:.1f} MB (full histories)."]
    for config in ("bp_step", "bp_frozen"):
        flags = [r["hidden_unchanged"] for r in per[config]]
        lines.append(f"{config}: Wih and bh exactly equal to their initial values in {flags.count('1')} of {len(flags)} runs.")
    lines += ["", "Weight movement in the pilot, median L2 distance from the start (EA: nearest initial member, a proxy):"]
    for s in movement_summary:
        lines.append(f"  {s['config']:<10} {s['group']:<4} median {s['median_l2']:.4f}, changed in {s['seeds_changed']} of "
                     f"{s['runs']} seeds ({s['reference'].split(' (')[0]})")
    lines += ["", f"Reruns of seed {PILOT_SEEDS[0]} identical to the saved runs: "
              + ", ".join(f"{c} {'yes' if ok else 'NO'}" for c, ok in repro.items()),
              "Step copies verified against the recorded SHA-256 hashes and the allowed substitutions."]
    return lines


def pilot(workers):
    commit = guard()
    errors = execute(all_tasks("pilot", PILOT_SEEDS, PILOT_RUNS, commit), workers, PILOT_LOG)
    if errors:
        sys.exit(f"{errors} pilot runs raised an error; see {PILOT_LOG}. Run again to retry them.")
    rows = list(completed(PILOT_LOG, "pilot").values())
    if PILOT_REPORT.exists():
        print(PILOT_REPORT.read_text(encoding="utf-8"))
        return
    from experiments.part_d import movement as part_d_movement
    repro = {c: reproduces(c, PILOT_SEEDS[0], PILOT_RUNS) for c in PILOT_CONFIGS}
    for c, same in repro.items():
        part_b.append_row(PILOT_LOG, LOG_COLUMNS, dict(timestamp=part_b.timestamp(), stage="pilot_repro", config=c,
                                                      method=CONFIGS[c]["method"], seed=PILOT_SEEDS[0], status="ok",
                                                      git_commit=commit, note="identical" if same else "DIFFERENT"))
    modules = load_part_d()
    summary = part_d_movement.summarise(part_d_movement.collect(modules, PILOT_CONFIGS, PILOT_SEEDS, PILOT_RUNS))
    lines = pilot_report(rows, PILOT_RUNS, repro, summary)
    common.write_new(PILOT_REPORT, "\n".join(lines) + "\n")
    print("\n".join(lines))


def main(workers):
    commit = guard()
    done = completed(PILOT_LOG, "pilot")
    if len(done) < len(PILOT_CONFIGS) * len(PILOT_SEEDS) or not PILOT_REPORT.exists():
        sys.exit("run the pilot first: python -m experiments.part_d.run pilot")
    tasks = all_tasks("main", OFFICIAL_SEEDS, RUNS, commit, CONFIGS, selected_ste_lr())
    errors = execute(tasks, workers, LOG)
    if errors:
        sys.exit(f"{errors} runs raised an error; they are logged in {LOG}. Run again to retry the same seeds.")


def selftest():
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    modules = load_part_d()
    step_mlp, step_ea, tanh_mlp = modules["step"], modules["ea"], modules["tanh"]
    check(step_mlp.HIDn == step_ea.HIDn == 4 and step_ea.individual_size == 22, "HIDn = 4 and individual_size = 22")
    check(step_mlp.X_test is None and step_ea.X_test is None and tanh_mlp.X_test is None, "the test arrays are removed")
    check(copy_problems() == [], "both copies match the recorded hashes and the allowed substitutions")
    tampered = {n: normalised(common.ROOT / n) for n in COPIES}
    tampered["project_ea_step.py"] = tampered["project_ea_step.py"].replace("fitness", "fitnes")
    check(len(copy_problems(tampered)) == 2, "a changed copy is refused by both the hash and the substitution check")
    check(step_mlp.step(np.array([-1.0, 0.0, 2.0])).tolist() == [-1.0, -1.0, 1.0], "step(z) is 1 for z > 0 and -1 otherwise")

    P = step_mlp.init_params(np.random.default_rng(7))
    X, T = step_mlp.X_train[:50], step_mlp.targets(step_mlp.y_train[:50])
    check(set(np.unique(step_mlp.forward(P, X)[0])) <= {-1.0, 1.0}, "hidden activations are -1 or 1")
    G = step_mlp.gradients(P, X, T)
    check(not G["Wih"].any() and not G["bh"].any(), "the true derivative gives exactly zero hidden gradients")
    loss = lambda Q: np.mean((step_mlp.forward(Q, X)[1] - T) ** 2)
    errors = []
    for k in ("Who", "bo"):
        for index in np.ndindex(P[k].shape):
            up, down = ({a: b.copy() for a, b in P.items()} for _ in range(2))
            up[k][index] += 1e-6
            down[k][index] -= 1e-6
            errors.append(abs((loss(up) - loss(down)) / 2e-6 - G[k][index]))
    check(max(errors) < 1e-7, f"output-layer gradients match finite differences (largest error {max(errors):.1e})")

    variants.apply(step_mlp, "ste")
    ste = step_mlp.gradients(P, X, T)
    check(ste["Wih"].any() and np.array_equal(ste["Who"], G["Who"]), "straight-through has hidden gradients and the same output gradients")
    variants.apply(step_mlp, "true")
    check(step_mlp.gradients is step_mlp.original_gradients and not step_mlp.gradients(P, X, T)["Wih"].any(),
          "applying a variant never leaks into the next run")
    variants.apply(tanh_mlp, "frozen")
    frozen = tanh_mlp.gradients(P, X, T)
    variants.apply(tanh_mlp, "true")
    original = tanh_mlp.gradients(P, X, T)
    check(not frozen["Wih"].any() and not frozen["bh"].any() and np.array_equal(frozen["Who"], original["Who"])
          and original["Wih"].any(), "the frozen control zeroes only the hidden gradients of the tanh network")

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        tiny = [make_task("test", "bp_step", 999, folder / "runs", "made-up", dict(max_cost=60)),
                make_task("test", "ea_step", 999, folder / "runs", "made-up", dict(max_cost=100)),
                make_task("test", "bp_frozen", 999, folder / "runs", "made-up", dict(max_cost=60)),
                make_task("test", "bp_ste", 999, folder / "runs", "made-up", dict(max_cost=60))]
        log = folder / "log.csv"
        planned = all_tasks("test", range(2), folder, "made-up", CONFIGS, 0.1)
        check({t["config"]: t["kwargs"] for t in planned}["bp_ste_tuned"] == dict(lr=0.1)
              and all(t["kwargs"] == {} for t in planned if t["config"] != "bp_ste_tuned") and len(planned) == 10,
              "only the tuned straight-through configuration receives the tuned learning rate")
        check(execute(tiny, 2, log) == 0, "four tiny runs execute in parallel without errors")
        rows = part_b.read_rows(log)
        check([r["status"] for r in rows].count("queued") == 4 and [r["status"] for r in rows].count("ok") == 4,
              "queued and finished rows are logged")
        ok = {r["config"]: r for r in rows if r["status"] == "ok"}
        check(ok["bp_step"]["hidden_unchanged"] == "1" and ok["bp_frozen"]["hidden_unchanged"] == "1"
              and ok["bp_ste"]["hidden_unchanged"] == "0" and ok["ea_step"]["hidden_unchanged"] == "",
              "hidden_unchanged: true for the true derivative and the frozen control, false for straight-through")
        with np.load(run_path(folder / "runs", "ea_step", 999)) as data:
            check(data["genome"].shape == (22,), "the EA run saves a genome of 22 numbers")
        check(execute(tiny, 2, log) == 0 and len(part_b.read_rows(log)) == 8, "a rerun skips logged runs")
        same = {(c, 999): dict(ok["bp_step"], config=c) for c in ("bp_ste", "bp_ste_tuned")}
        for c in ("bp_ste", "bp_ste_tuned"):
            np.savez_compressed(run_path(folder / "runs", c, 999), history=np.ones((2, 3)), **{k: np.zeros(2) for k in ("Wih", "bh", "Who", "bo")})
        check(tuned_differences(same, folder / "runs", [999]) == [], "identical default and tuned straight-through runs show no difference")
        np.savez_compressed(run_path(folder / "runs", "bp_ste_tuned", 999), history=np.ones((2, 3)), **{k: np.ones(2) for k in ("Wih", "bh", "Who", "bo")})
        check(tuned_differences(same, folder / "runs", [999]) == [(999, "history or weights")], "a differing weight is reported")
        same["bp_ste_tuned", 999]["cost_spent"] = "1"
        check((999, "cost_spent") in tuned_differences(same, folder / "runs", [999]), "a differing logged field is reported")
        bad = make_task("test", "bp_step", 998, folder / "runs", "made-up", dict(not_a_setting=1))
        check(execute([bad], 1, log) == 1 and part_b.read_rows(log)[-1]["status"] == "error", "errors are logged")
    print("part D plumbing passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("pilot", "main", "selftest"))
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.command == "selftest":
        selftest()
    else:
        {"pilot": pilot, "main": main}[arguments.command](arguments.workers)
