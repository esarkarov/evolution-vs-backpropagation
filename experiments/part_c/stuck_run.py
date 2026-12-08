from experiments import common

import argparse
import itertools

import numpy as np

from experiments.part_b import run as part_b
from experiments.part_c import run as part_c
from experiments.part_c import stats as part_c_stats

PARAMS = ("Wih", "bh", "Who", "bo")
SOLVED_COUNT = 3
LINE_POINTS = 201
HESSIAN_STEPS = (1e-4, 1e-5, 1e-6)
MAIN_STEP = 1e-5
FLAT = 1e-6
SATURATED = 0.95
PARALLEL_DEGREES = 15.0
BARRIER = 1e-6
SUMMARY = common.RESULTS / "part_c" / "part_c_stuck_summary.csv"
HESSIAN = common.RESULTS / "part_c" / "part_c_stuck_hessian.csv"
LINES = common.RESULTS / "part_c" / "part_c_stuck_lines.csv"
CURVES = common.RESULTS / "part_c" / "part_c_stuck_line_curves.csv"
REPORT = common.RESULTS / "part_c" / "part_c_stuck_report.txt"


def flatten(P):
    return np.concatenate([P[k].ravel() for k in PARAMS])


def unflatten(vector, like):
    result, start = {}, 0
    for k in PARAMS:
        size = like[k].size
        result[k] = vector[start:start + size].reshape(like[k].shape)
        start += size
    return result


def training_loss(mlp, P, X, T):
    return float(np.mean((mlp.forward(P, X)[1] - T) ** 2))


def gradient_vector(mlp, P, X, T):
    return flatten(mlp.gradients(P, X, T))


def numeric_hessian(gradient, theta, step):
    n = len(theta)
    H = np.empty((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = step
        H[:, i] = (gradient(theta + e) - gradient(theta - e)) / (2 * step)
    return H


def equivalents(P):
    result = []
    for order in ((0, 1), (1, 0)):
        for signs in itertools.product((1.0, -1.0), repeat=2):
            s, o = np.array(signs), list(order)
            result.append(dict(Wih=P["Wih"][:, o] * s, bh=P["bh"][o] * s, Who=P["Who"][o, :] * s[:, None],
                               bo=P["bo"].copy()))
    return result


def equivalent_name(index):
    order = "kept order" if index < 4 else "swapped"
    signs = ("++", "+-", "-+", "--")[index % 4]
    return f"{order}, signs {signs}"


def saturation(mlp, P, X):
    H, O = mlp.forward(P, X)
    result = {}
    for name, A in (("hidden", H), ("output", O)):
        result[name] = [dict(unit=j + 1, mean_abs=float(np.abs(A[:, j]).mean()),
                             share_saturated=float((np.abs(A[:, j]) > SATURATED).mean()),
                             mean_derivative=float((1 - A[:, j] ** 2).mean())) for j in range(A.shape[1])]
    return result


def hidden_geometry(mlp, P, X):
    normals = P["Wih"].T
    cosine = abs(normals[0] @ normals[1]) / (np.linalg.norm(normals[0]) * np.linalg.norm(normals[1]))
    H, _ = mlp.forward(P, X)
    return dict(angle_degrees=float(np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0)))),
                correlation=float(np.corrcoef(H[:, 0], H[:, 1])[0, 1]),
                lines=[dict(unit=j + 1, w1=float(P["Wih"][0, j]), w2=float(P["Wih"][1, j]), bias=float(P["bh"][j]))
                       for j in range(2)])


def hessian_report(mlp, P, X, T):
    theta = flatten(P)
    gradient = lambda v: gradient_vector(mlp, unflatten(v, P), X, T)
    result = {}
    for step in HESSIAN_STEPS:
        H = numeric_hessian(gradient, theta, step)
        asymmetry = float(np.abs(H - H.T).max() / max(np.abs(H).max(), 1e-300))
        result[step] = dict(eigenvalues=np.linalg.eigvalsh((H + H.T) / 2), asymmetry=asymmetry)
    main = result[MAIN_STEP]["eigenvalues"]
    spread = max(float(np.abs(result[s]["eigenvalues"] - main).max()) for s in HESSIAN_STEPS)
    return dict(by_step=result, negative=int((main < -FLAT).sum()), flat=int((np.abs(main) <= FLAT).sum()),
                positive=int((main > FLAT).sum()), step_spread=spread)


def line_losses(mlp, stuck, solved, X, T):
    a, b = flatten(stuck), flatten(solved)
    t = np.linspace(0.0, 1.0, LINE_POINTS)
    return t, np.array([training_loss(mlp, unflatten((1 - s) * a + s * b, stuck), X, T) for s in t])


def line_summary(losses):
    return dict(start=float(losses[0]), end=float(losses[-1]), highest=float(losses.max()),
                barrier=float(losses.max() - losses[0]), no_barrier=bool(losses.max() - losses[0] <= BARRIER),
                at_peak=float(np.argmax(losses) / (len(losses) - 1)))


def select_stuck(rows):
    failed = [r for r in rows if r["success"] == "0"]
    if not failed:
        return None
    accuracies = sorted(float(r["best_valid_acc"]) for r in failed)
    middle = accuracies[(len(accuracies) - 1) // 2]
    return min((r for r in failed if float(r["best_valid_acc"]) == middle), key=part_c_stats.seed_of)


def load_weights(row, folder=part_c.SOURCE_RUNS, config="bp"):
    with np.load(part_c.run_path(folder, config, int(row["seed"]))) as data:
        return {k: data[k].copy() for k in PARAMS}, data["history"].copy(), int(data["history_step"])


def full_history(row, history, step):
    if step == 1:
        return history
    mlp, _ = part_c.load_part_c()
    _, rerun = mlp.train(int(row["seed"]))
    if int(rerun[-1, 0]) != int(row["cost_spent"]) or float(rerun[-1, 2]) != float(row["best_valid_acc"]):
        raise RuntimeError("the rerun does not match the logged run")
    return rerun


def choose(rows_by_config):
    main_rows = rows_by_config["bp"]
    chosen = select_stuck(main_rows)
    config = "bp"
    if chosen is None:
        chosen, config = select_stuck(rows_by_config["restart"]), "restart"
    return chosen, config


def analyse(mlp, rows_by_config, folder=part_c.SOURCE_RUNS):
    chosen, config = choose(rows_by_config)
    if chosen is None:
        return None
    X, y = mlp.train_set
    T = mlp.targets(y)
    stuck, history, step = load_weights(chosen, folder, config)
    history = full_history(chosen, history, step)
    successes = sorted((r for r in rows_by_config["bp"] if r["success"] == "1"), key=part_c_stats.seed_of)
    solved = [dict(seed=int(r["seed"]), weights=load_weights(r, folder)[0]) for r in successes[:SOLVED_COUNT]]
    result = dict(row=chosen, config=config, weights=stuck, history=history,
                  failed=sorted(rows_by_config["bp"], key=part_c_stats.seed_of), loss=training_loss(mlp, stuck, X, T))
    result["rmse"] = float(np.sqrt(result["loss"]))
    gradient = gradient_vector(mlp, stuck, X, T)
    result.update(gradient_norm=float(np.linalg.norm(gradient)), saturation=saturation(mlp, stuck, X),
                  geometry=hidden_geometry(mlp, stuck, X), hessian=hessian_report(mlp, stuck, X, T))
    lines = []
    for network in solved:
        for index, other in enumerate(equivalents(network["weights"])):
            t, losses = line_losses(mlp, stuck, other, X, T)
            lines.append(dict(solved_seed=network["seed"], equivalent=index, t=t, losses=losses,
                              **line_summary(losses)))
    result["lines"], result["solved"] = lines, solved
    return result


def h6(result):
    parallel = result["geometry"]["angle_degrees"] <= PARALLEL_DEGREES
    barrier = all(not line["no_barrier"] for line in result["lines"])
    return parallel, barrier


def describe(result, rows_by_config):
    if result is None:
        return ["No backpropagation run failed to reach the target, so there is no stuck run to analyse."]
    row, g, hs, sat = result["row"], result["geometry"], result["hessian"], result["saturation"]
    failed = [r for r in result["failed"] if r["success"] == "0"]
    lines = [f"Stuck run: backpropagation, 2-2-2 network, seed {row['seed']} "
             f"({'official seeds 0-29' if result['config'] == 'bp' else 'restart runs'}), chosen by the lower "
             f"median kept validation accuracy among {len(failed)} failed runs (ties: lowest seed).",
             f"Kept validation accuracy {float(row['best_valid_acc']):.3f}, stop reason {row['stop_reason']}, cost spent "
             f"{int(row['cost_spent']):,}, {row['history_rows']} epochs. Analysis is of the network the run returns, on "
             "the full training set, with the loss mean((O - T)^2).",
             "Kept validation accuracy of all failed runs in seeds 0-29: "
             + ", ".join(f"{r['seed']}: {float(r['best_valid_acc']):.3f}" for r in failed), "",
             f"Training loss {result['loss']:.6f} (RMSE {result['rmse']:.6f}); gradient norm {result['gradient_norm']:.3e}.",
             "Saturation on the training set (mean |a|, share above 0.95, mean 1 - a^2):"]
    for name in ("hidden", "output"):
        for u in sat[name]:
            lines.append(f"  {name} unit {u['unit']}: {u['mean_abs']:.3f}, {u['share_saturated']:.3f}, {u['mean_derivative']:.3f}")
    lines += ["Hidden boundaries w1*x1 + w2*x2 + b = 0:"]
    for u in g["lines"]:
        lines.append(f"  unit {u['unit']}: {u['w1']:.4f}*x1 + {u['w2']:.4f}*x2 + {u['bias']:.4f} = 0")
    lines += [f"  acute angle between the two boundary lines {g['angle_degrees']:.1f} degrees; correlation of the two "
              f"hidden activations {g['correlation']:.3f}", "",
              f"Hessian of the training loss (central differences of gradients(), 12 parameters), steps "
              f"{', '.join(f'{s:g}' for s in HESSIAN_STEPS)}:"]
    main = hs["by_step"][MAIN_STEP]["eigenvalues"]
    lines += [f"  eigenvalues at step {MAIN_STEP:g}: " + ", ".join(f"{v:.3e}" for v in main),
              f"  negative (< -{FLAT:g}): {hs['negative']}, near zero (|value| <= {FLAT:g}): {hs['flat']}, "
              f"positive: {hs['positive']}; largest difference between steps {hs['step_spread']:.2e}; largest "
              f"asymmetry {max(v['asymmetry'] for v in hs['by_step'].values()):.2e}", "",
              f"Loss along the straight line to each of {len(result['solved'])} solved networks "
              f"(seeds {', '.join(str(s['seed']) for s in result['solved'])}), each with its 8 equivalent versions "
              "(hidden-unit order and signs):"]
    for seed in sorted({line["solved_seed"] for line in result["lines"]}):
        group = [line for line in result["lines"] if line["solved_seed"] == seed]
        none = sum(line["no_barrier"] for line in group)
        best = min(group, key=lambda line: line["barrier"])
        lines.append(f"  solved seed {seed}: {none} of {len(group)} lines without a barrier; smallest barrier "
                     f"{best['barrier']:.3e} ({equivalent_name(best['equivalent'])}); largest "
                     f"{max(line['barrier'] for line in group):.3e}")
    parallel, barrier = h6(result)
    lines += ["", f"H6 (exploratory): boundaries within {PARALLEL_DEGREES:g} degrees of parallel: "
                  f"{'yes' if parallel else 'no'}; a barrier above {BARRIER:g} on all {len(result['lines'])} lines: "
                  f"{'yes' if barrier else 'no'}; H6 {'held' if parallel and barrier else 'not held'}.",
              "Caveats: a barrier on a straight line does not prove that no downhill path exists; a line without a "
              "barrier would show that the point is not a local minimum. The Hessian describes curvature at this one "
              "point, which is not an exact critical point; eigenvalues near zero leave the second-order test "
              "inconclusive. The lines depend on which solved networks are used."]
    return lines


def tables(result):
    summary = [dict(key="seed", value=result["row"]["seed"]), dict(key="loss", value=result["loss"]),
               dict(key="gradient_norm", value=result["gradient_norm"]),
               dict(key="boundary_angle_degrees", value=result["geometry"]["angle_degrees"]),
               dict(key="hidden_correlation", value=result["geometry"]["correlation"]),
               dict(key="hessian_negative", value=result["hessian"]["negative"]),
               dict(key="hessian_near_zero", value=result["hessian"]["flat"]),
               dict(key="hessian_positive", value=result["hessian"]["positive"])]
    for name in ("hidden", "output"):
        for u in result["saturation"][name]:
            summary += [dict(key=f"{name}_{u['unit']}_{k}", value=u[k]) for k in ("mean_abs", "share_saturated", "mean_derivative")]
    hessian = [dict(step=step, index=i + 1, eigenvalue=float(v))
               for step, entry in result["hessian"]["by_step"].items() for i, v in enumerate(entry["eigenvalues"])]
    lines = [dict(solved_seed=line["solved_seed"], equivalent=equivalent_name(line["equivalent"]), start=line["start"],
                  end=line["end"], highest=line["highest"], barrier=line["barrier"], no_barrier=line["no_barrier"],
                  t_at_highest=line["at_peak"]) for line in result["lines"]]
    curves = [dict(solved_seed=line["solved_seed"], equivalent=equivalent_name(line["equivalent"]), t=float(t),
                   loss=float(v)) for line in result["lines"] for t, v in zip(line["t"], line["losses"])]
    return summary, hessian, lines, curves


def report():
    commit = part_b.guard()
    common.refuse_existing(SUMMARY, HESSIAN, LINES, CURVES, REPORT)
    mlp, _ = part_c.load_part_c()
    rows_by_config = part_c_stats.load_rows()
    result = analyse(mlp, rows_by_config)
    lines = describe(result, rows_by_config) + ["", f"Analysed at commit {commit}."]
    if result is not None:
        for path, rows in zip((SUMMARY, HESSIAN, LINES, CURVES), tables(result)):
            part_b.write_table(path, rows)
    common.write_new(REPORT, "\n".join(lines) + "\n")
    print("\n".join(lines))


def selftest():
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    mlp, _ = part_c.load_part_c()
    rng = np.random.default_rng(5)
    A = rng.normal(size=(12, 12))
    A = A + A.T
    check(np.allclose(numeric_hessian(lambda v: A @ v, rng.normal(size=12), 1e-5), A, atol=1e-8),
          "numeric Hessian recovers a known quadratic")
    P = mlp.init_params(rng)
    check(all(np.array_equal(unflatten(flatten(P), P)[k], P[k]) for k in PARAMS), "flatten and unflatten agree")
    X, y = mlp.train_set
    T = mlp.targets(y)
    outputs = mlp.forward(P, X)[1]
    variants = equivalents(P)
    check(len(variants) == 8 and all(np.allclose(mlp.forward(v, X)[1], outputs) for v in variants),
          "the 8 equivalent networks compute the same function")
    check(len({tuple(np.round(flatten(v), 9)) for v in variants}) == 8, "the 8 equivalents are distinct parameter vectors")
    h = hessian_report(mlp, P, X, T)
    check(h["by_step"][MAIN_STEP]["asymmetry"] < 1e-6 and h["step_spread"] < 1e-4 and h["negative"] + h["flat"]
          + h["positive"] == 12, "Hessian of the real loss is symmetric and stable across steps")
    G = gradient_vector(mlp, P, X, T)
    numeric = np.array([(training_loss(mlp, unflatten(flatten(P) + e, P), X, T)
                         - training_loss(mlp, unflatten(flatten(P) - e, P), X, T)) / 2e-6
                        for e in 1e-6 * np.eye(12)])
    check(np.allclose(G, numeric, atol=1e-7), "gradient vector matches finite differences of the loss")
    t, losses = line_losses(mlp, P, variants[3], X, T)
    check(t[0] == 0 and t[-1] == 1 and np.isclose(losses[0], training_loss(mlp, P, X, T)), "line starts at the stuck network")
    check(np.isclose(losses[-1], training_loss(mlp, variants[3], X, T)), "line ends at the solved network")
    flat = line_summary(np.array([1.0, 0.5, 0.2]))
    peaked = line_summary(np.array([0.3, 0.8, 0.1]))
    check(flat["no_barrier"] and not peaked["no_barrier"] and np.isclose(peaked["barrier"], 0.5) and peaked["at_peak"] == 0.5,
          "barrier summary")
    parallel = dict(Wih=np.array([[1.0, 2.0], [1.0, 2.0]]), bh=np.zeros(2), Who=np.eye(2), bo=np.zeros(2))
    check(hidden_geometry(mlp, parallel, X)["angle_degrees"] < 1e-3, "parallel hidden boundaries have angle 0")
    sat = saturation(mlp, dict(Wih=np.full((2, 2), 50.0), bh=np.zeros(2), Who=np.eye(2), bo=np.zeros(2)), X)
    check(sat["hidden"][0]["share_saturated"] > 0.9 and sat["hidden"][0]["mean_derivative"] < 0.1, "saturation measures")

    rows = [dict(seed=str(s), success="0", best_valid_acc=str(a)) for s, a in
            [(3, 0.89), (5, 0.85), (7, 0.89), (9, 0.95), (11, 0.88)]]
    check(select_stuck(rows)["seed"] == "3", "lower median accuracy 0.89, lowest seed")
    check(select_stuck(rows[:4])["seed"] == "3", "even count: the lower of the two middle values, lowest seed")
    check(select_stuck([dict(seed="1", success="1", best_valid_acc="0.99")]) is None, "no failures: no stuck run")
    print("stuck-run analysis passed on made-up data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="report", choices=("report", "selftest"))
    {"report": report, "selftest": selftest}[parser.parse_args().command]()
