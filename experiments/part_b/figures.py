from experiments import common

import argparse
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.part_b import run as part_b
from experiments.part_b import stats

FIGURES = common.OUTPUT / "figures" / "part_b"
CHOSEN = common.RESULTS / "part_b" / "part_b_boundary_runs.csv"
ECDF = "part_b_ecdf"
SECONDARY = "part_b_ecdf_secondary"
BOUNDARIES = "part_b_boundaries"
SECONDARY_TARGETS = (0.95, 0.97)
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
METHOD_STYLE = {"bp": dict(color="#257de0", linestyle="-"), "ea": dict(color="#f47230", linestyle=(0, (5, 1.5)))}
CLASS_COLORS = ("#00b894", "#6a4ce2")
CLASS_MARKERS = ("o", "^")
NEITHER = "#8c8c8c"
GRID_POINTS = 400

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": AXIS, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})


def save(figure, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(folder / f"{name}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(figure)


def ecdf_points(costs, left, right):
    reached = np.sort(costs[np.isfinite(costs)])
    x = np.r_[left, reached, right]
    y = np.r_[0, np.arange(1, len(reached) + 1), len(reached)] / len(costs)
    return x, y


def draw_ecdf(axis, runs, target):
    costs = {m: np.array([stats.cost_to_target(r["history"], target) for r in runs[m]]) for m in part_b.METHODS}
    pooled = np.concatenate(list(costs.values()))
    pooled = pooled[np.isfinite(pooled)]
    left, right = (pooled.min() / 1.6, pooled.max() * 1.6) if len(pooled) else (1, 150_000)
    for method in part_b.METHODS:
        reached = int(np.isfinite(costs[method]).sum())
        x, y = ecdf_points(costs[method], left, right)
        axis.step(x, y, where="post", linewidth=2, **METHOD_STYLE[method],
                  label=f"{part_b.NAMES[method]}: {reached}/{len(costs[method])} runs reached it")
    axis.set_xscale("log")
    axis.set_xlim(left, right)
    axis.set_ylim(0, 1.03)
    axis.set_xlabel("Cost (passes over the training set, log scale)")
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def ecdf_figure(runs, folder):
    figure, axis = plt.subplots(figsize=(6.4, 3.8))
    draw_ecdf(axis, runs, stats.TARGET)
    axis.set_ylabel("Fraction of all 30 runs at target")
    axis.set_title(f"Cost to reach validation accuracy ≥ {stats.TARGET} (30 seeds per method, 0–29)", loc="left")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, handlelength=3)
    save(figure, folder, ECDF)


def secondary_figure(runs, folder):
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True, layout="constrained")
    for axis, target in zip(axes, SECONDARY_TARGETS):
        draw_ecdf(axis, runs, target)
        axis.set_title(f"Secondary target: validation accuracy ≥ {target}", loc="left")
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), handlelength=3)
    axes[0].set_ylabel("Fraction of all 30 runs at target")
    figure.suptitle("Secondary analysis, not the official target (the same 30 seeds per method, 0–29)",
                    x=0.01, ha="left")
    save(figure, folder, SECONDARY)


def pick_run(runs, target):
    costs = [stats.cost_to_target(r["history"], target) for r in runs]
    successful = np.isfinite(costs).any()
    values = costs if successful else [r["history"][-1, 2] for r in runs]
    ordered = np.sort([v for v in values if np.isfinite(v)])
    median = ordered[(len(ordered) - 1) // 2]
    run = min((r for r, v in zip(runs, values) if v == median), key=lambda r: r["seed"])
    return run, bool(successful)


def outputs(method, weights, X, modules):
    mlp, ea = modules
    return mlp.forward(weights, X)[1] if method == "bp" else ea.forward(weights["genome"], X)


def regions(out):
    labels = np.full(len(out), 2)
    labels[(out[:, 0] > 0) & (out[:, 1] < 0)] = 0
    labels[(out[:, 0] < 0) & (out[:, 1] > 0)] = 1
    return labels


def boundary_figure(runs, modules, folder, table):
    mlp = modules[0]
    sets = (mlp.train_set, mlp.valid_set)
    points = np.vstack([s[0] for s in sets])
    low, high = points.min(axis=0) - 0.35, points.max(axis=0) + 0.35
    grid_x, grid_y = np.meshgrid(np.linspace(low[0], high[0], GRID_POINTS), np.linspace(low[1], high[1], GRID_POINTS))
    grid = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    fills = ListedColormap([to_rgba(CLASS_COLORS[0], 0.16), to_rgba(CLASS_COLORS[1], 0.16), to_rgba(NEITHER, 0.45)])
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), sharey=True, layout="constrained")
    figure.get_layout_engine().set(h_pad=0.1)
    rows = []
    for axis, method in zip(axes, part_b.METHODS):
        run, successful = pick_run(runs[method], stats.TARGET)
        labels = regions(outputs(method, run["weights"], grid, modules)).reshape(grid_x.shape)
        axis.pcolormesh(grid_x, grid_y, labels, cmap=fills, vmin=-0.5, vmax=2.5, shading="nearest", rasterized=True)
        accuracies = []
        for (X, y), size, edge, width, alpha in ((sets[0], 7, "none", 0.0, 0.55), (sets[1], 24, INK, 0.7, 1.0)):
            for label in (0, 1):
                axis.scatter(*X[y == label].T, s=size, marker=CLASS_MARKERS[label], c=CLASS_COLORS[label],
                             edgecolors=edge, linewidths=width, alpha=alpha)
            accuracies.append(float(np.mean(regions(outputs(method, run["weights"], X, modules)) == y)))
        cost = stats.cost_to_target(run["history"], stats.TARGET)
        status = f"cost to target {cost:,.0f}" if successful else "did not reach the target"
        axis.set_title(f"{part_b.NAMES[method]}, seed {run['seed']}\n{status}; train {accuracies[0]:.3f}, "
                       f"validation {accuracies[1]:.3f}", loc="left")
        axis.set_aspect("equal")
        axis.set_xlim(low[0], high[0])
        axis.set_ylim(low[1], high[1])
        axis.set_xlabel("x₁")
        rows.append(dict(method=method, seed=run["seed"], seeds_chosen_from="0-29", successful=successful,
                         cost_to_target=int(cost) if successful else "not reached",
                         train_accuracy=accuracies[0], valid_accuracy=accuracies[1]))
    axes[0].set_ylabel("x₂")
    handles = [Line2D([], [], linestyle="none", marker=CLASS_MARKERS[i], color=CLASS_COLORS[i], label=f"class {i}")
               for i in (0, 1)]
    handles += [Line2D([], [], linestyle="none", marker="o", color=MUTED, markersize=3, label="train point"),
                Line2D([], [], linestyle="none", marker="o", markerfacecolor=MUTED, markeredgecolor=INK,
                       markersize=6, label="validation point")]
    handles += [Patch(color=to_rgba(CLASS_COLORS[i], 0.16), label=f"predicts class {i}") for i in (0, 1)]
    handles += [Patch(color=to_rgba(NEITHER, 0.45), label="predicts neither")]
    figure.legend(handles=handles, loc="outside lower center", ncol=4)
    figure.suptitle("One network per method, the median successful run of 30 seeds (0–29)", x=0.01, ha="left")
    save(figure, folder, BOUNDARIES)
    part_b.write_table(table, rows)
    return rows


def draw(runs, modules, folder, table):
    ecdf_figure(runs, folder)
    secondary_figure(runs, folder)
    return boundary_figure(runs, modules, folder, table)


def check_networks(runs, modules):
    mlp = modules[0]
    X, y = mlp.valid_set
    for method in part_b.METHODS:
        for run in runs[method]:
            if np.mean(regions(outputs(method, run["weights"], X, modules)) == y) != run["history"][-1, 2]:
                raise RuntimeError(f"{method} seed {run['seed']}: the saved network does not match its history")


def report():
    part_b.guard()
    common.refuse_existing(CHOSEN, *(FIGURES / f"{name}.{suffix}" for name in (ECDF, SECONDARY, BOUNDARIES)
                                     for suffix in ("pdf", "png")))
    runs, modules = part_b.load_runs(), common.load_project()
    check_networks(runs, modules)
    rows = draw(runs, modules, FIGURES, CHOSEN)
    for row in rows:
        print(f"{part_b.NAMES[row['method']]}: boundary of seed {row['seed']}, cost to target {row['cost_to_target']}")
    print(f"figures written to {FIGURES}")


def selftest(folder):
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    def history(cost, final_acc=0.99):
        return np.array([(cost / 2, 0.5, 0.9), (cost, 0.3, final_acc)])

    made = [dict(seed=s, history=history(c)) for s, c in enumerate([9, 6, 6, 12, 3, 15])]
    check(pick_run(made, 0.99)[0]["seed"] == 1, "boundary run: lower median cost 6, lowest seed 1")
    made.append(dict(seed=6, history=history(500, 0.9)))
    check(pick_run(made, 0.99)[0]["seed"] == 1, "failed runs do not enter the median cost")
    lost = [dict(seed=s, history=history(100, a)) for s, a in enumerate([0.9, 0.95, 0.93, 0.97])]
    run, successful = pick_run(lost, 0.99)
    check(run["seed"] == 2 and not successful, "no success: lower median best validation accuracy")
    x, y = ecdf_points(np.array([4.0, 2.0, np.inf, np.inf]), 1.0, 10.0)
    check(list(x) == [1, 2, 4, 10] and list(y) == [0, 0.25, 0.5, 0.5], "the ECDF is divided by all runs")
    check(list(regions(np.array([(1, -1), (-1, 1), (1, 1), (-1, -1), (0, -1)]))) == [0, 1, 2, 2, 2],
          "regions follow the accuracy rule")

    folder.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="made_up_", dir=folder))
    modules = common.load_project()
    mlp, ea = modules
    rng = np.random.default_rng(999)
    runs = {}
    for method, scale in (("bp", 20), ("ea", 3000)):
        runs[method] = []
        for seed in part_b.SEEDS:
            if method == "bp":
                weights = {k: 3 * v + rng.normal(0, 1, v.shape) for k, v in mlp.init_params(rng).items()}
            else:
                weights = dict(genome=rng.normal(0, 3, ea.individual_size))
            cost = float(int(scale * np.exp(rng.normal(0, 0.8))) + 3)
            rows = [(cost / 4, 0.6, 0.95), (cost / 2, 0.5, 0.97), (cost, 0.3, 0.99)]
            runs[method].append(dict(seed=seed, history=np.array(rows[:2] if seed % 7 == 0 else rows),
                                     weights=weights))
    for run in runs["bp"][:2]:
        accuracy = mlp.accuracy(run["weights"], mlp.valid_set)
        X, y = mlp.valid_set
        check(np.mean(regions(outputs("bp", run["weights"], X, modules)) == y) == accuracy,
              f"regions reproduce accuracy() on a made-up network, seed {run['seed']}")
    draw(runs, modules, folder, folder / "made_up_boundary_runs.csv")
    print(f"made-up figures written to {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="report", choices=("report", "selftest"))
    parser.add_argument("--out", type=Path, help="folder for the made-up figures of the self-test")
    arguments = parser.parse_args()
    if arguments.command == "report":
        report()
    elif arguments.out is None:
        parser.error("selftest needs --out")
    else:
        selftest(arguments.out)
