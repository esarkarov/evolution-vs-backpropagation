from experiments import common

import argparse
import tempfile
from pathlib import Path

import numpy as np

from experiments.part_b import figures
from experiments.part_b import run as part_b
from experiments.part_c import run as part_c
from experiments.part_c import stats as part_c_stats
from experiments.part_c import stuck_run as part_c_stuck
from experiments.part_b import stats
from experiments.part_b.figures import INK, MUTED, GRID, plt
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FIGURES = common.OUTPUT / "figures" / "part_c"
ECDF = "part_c_ecdf"
CURVE = "part_c_stuck_curve"
BOUNDARY = "part_c_stuck_boundary"
LINE = "part_c_stuck_line"
OUTPUT_FILES = [f"{name}.{suffix}" for name in (ECDF, CURVE, BOUNDARY, LINE) for suffix in ("pdf", "png")]
SERIES = (("bp", "Backpropagation, single run", "#257de0", "-"),
          ("ea30", "EA, population 30", "#f47230", (0, (5, 1.5))),
          ("ea200", "EA, population 200", "#00b894", (0, (1, 1.2))),
          ("ea1000", "EA, population 1000", "#f2a600", (0, (6, 1.5, 1, 1.5))),
          ("restart_first", "Backpropagation, 10 restarts (stop at first success)", "#ee7fac", (0, (3, 1.2))))
CLASS_COLORS, CLASS_MARKERS = figures.CLASS_COLORS, figures.CLASS_MARKERS
GRID_POINTS = 300


def ecdf_figure(entries, folder):
    pooled = np.concatenate([entries[name]["cost"] for name, *_ in SERIES])
    pooled = pooled[np.isfinite(pooled)]
    left, right = pooled.min() / 1.6, pooled.max() * 1.6
    figure, axis = plt.subplots(figsize=(6.8, 4.2))
    for name, label, color, style in SERIES:
        cost = entries[name]["cost"]
        x, y = figures.ecdf_points(cost, left, right)
        axis.step(x, y, where="post", linewidth=2, color=color, linestyle=style,
                  label=f"{label}: {int(np.isfinite(cost).sum())}/{len(cost)}")
    axis.set_xscale("log")
    axis.set_xlim(left, right)
    axis.set_ylim(0, 1.03)
    axis.set_xlabel("Cost (passes over the training set, log scale)")
    axis.set_ylabel("Fraction of all runs (or groups) at target")
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.set_title("2-2-2: cost to reach validation accuracy ≥ 0.99\n(30 seeds per method; restarts: 30 groups of 10 runs)",
                   loc="left")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, handlelength=3)
    figures.save(figure, folder, ECDF)


def curve_figure(result, folder):
    row = result["row"]
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(6.8, 5.2), sharex=True, layout="constrained")
    for failed in result["failed"]:
        if failed["success"] == "0" and failed["seed"] != row["seed"] and result["config"] == "bp":
            _, other, step = part_c_stuck.load_weights(failed, result["folder"])
            top.plot(other[:, 0], other[:, 1], color="#c2c2c2", linewidth=0.8)
            bottom.plot(other[:, 0], other[:, 2], color="#c2c2c2", linewidth=0.8)
    history = result["history"]
    top.plot(history[:, 0], history[:, 1], color="#257de0", linewidth=2)
    bottom.plot(history[:, 0], history[:, 2], color="#257de0", linewidth=2)
    bottom.axhline(0.99, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    bottom.annotate("target 0.99", (history[0, 0] * 1.1 if history[0, 0] > 0 else 3, 0.99), va="bottom", color=MUTED)
    top.set_ylabel("Train RMSE (current network)")
    bottom.set_ylabel("Validation accuracy (kept network)")
    bottom.set_xlabel("Cost (passes over the training set, log scale)")
    top.set_xscale("log")
    for axis in (top, bottom):
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
    handles = [Line2D([], [], color="#257de0", linewidth=2, label=f"stuck run, seed {row['seed']}"),
               Line2D([], [], color="#c2c2c2", linewidth=1, label="other failed runs, seeds 0–29")]
    top.legend(handles=handles, loc="upper right")
    figure.suptitle("Backpropagation on the 2-2-2 network: training curve of the stuck run", x=0.01, ha="left")
    figures.save(figure, folder, CURVE)


def boundary_figure(mlp, result, folder):
    P, row = result["weights"], result["row"]
    sets = (mlp.train_set, mlp.valid_set)
    points = np.vstack([s[0] for s in sets])
    low, high = points.min(axis=0) - 0.35, points.max(axis=0) + 0.35
    gx, gy = np.meshgrid(np.linspace(low[0], high[0], GRID_POINTS), np.linspace(low[1], high[1], GRID_POINTS))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    labels = figures.regions(mlp.forward(P, grid)[1]).reshape(gx.shape)
    fills = ListedColormap([to_rgba(CLASS_COLORS[0], 0.16), to_rgba(CLASS_COLORS[1], 0.16),
                            to_rgba(figures.NEITHER, 0.45)])
    figure, (left, right) = plt.subplots(1, 2, figsize=(9.2, 4.6), layout="constrained")
    left.pcolormesh(gx, gy, labels, cmap=fills, vmin=-0.5, vmax=2.5, shading="nearest", rasterized=True)
    for (X, y), size, edge, width, alpha in ((sets[0], 7, "none", 0.0, 0.55), (sets[1], 24, INK, 0.7, 1.0)):
        for label in (0, 1):
            left.scatter(*X[y == label].T, s=size, marker=CLASS_MARKERS[label], c=CLASS_COLORS[label], edgecolors=edge,
                         linewidths=width, alpha=alpha)
    styles = ("-", (0, (5, 2)))
    for j in range(2):
        left.contour(gx, gy, P["Wih"][0, j] * gx + P["Wih"][1, j] * gy + P["bh"][j], levels=[0], colors=INK,
                     linestyles=[styles[j]], linewidths=1.6)
    left.set_xlim(low[0], high[0])
    left.set_ylim(low[1], high[1])
    left.set_aspect("equal")
    left.set_xlabel("x₁")
    left.set_ylabel("x₂")
    left.set_title("Decision regions and the two hidden boundaries", loc="left")
    hidden, _ = mlp.forward(P, sets[0][0])
    for label in (0, 1):
        right.scatter(*hidden[sets[0][1] == label].T, s=9, marker=CLASS_MARKERS[label], c=CLASS_COLORS[label], alpha=0.6)
    axis_values = np.linspace(-1.1, 1.1, GRID_POINTS)
    hx, hy = np.meshgrid(axis_values, axis_values)
    for k in range(2):
        right.contour(hx, hy, P["Who"][0, k] * hx + P["Who"][1, k] * hy + P["bo"][k], levels=[0], colors=INK,
                      linestyles=[styles[k]], linewidths=1.6)
    right.set_xlim(-1.1, 1.1)
    right.set_ylim(-1.1, 1.1)
    right.set_aspect("equal")
    right.set_xlabel("hidden unit 1 activation")
    right.set_ylabel("hidden unit 2 activation")
    right.set_title("Training points in hidden space; output sign lines", loc="left")
    handles = [Line2D([], [], linestyle="none", marker=CLASS_MARKERS[i], color=CLASS_COLORS[i], label=f"class {i}")
               for i in (0, 1)]
    handles += [Line2D([], [], color=INK, linestyle=styles[j], label=f"hidden unit {j + 1} boundary / output {j + 1} = 0")
                for j in range(2)]
    handles += [Patch(color=to_rgba(CLASS_COLORS[i], 0.16), label=f"predicts class {i}") for i in (0, 1)]
    handles += [Patch(color=to_rgba(figures.NEITHER, 0.45), label="predicts neither")]
    figure.legend(handles=handles, loc="outside lower center", ncol=4)
    figure.suptitle(f"Stuck run, seed {row['seed']}: kept network, validation accuracy {float(row['best_valid_acc']):.3f}",
                    x=0.01, ha="left")
    figures.save(figure, folder, BOUNDARY)


def line_figure(result, folder):
    seeds = sorted({line["solved_seed"] for line in result["lines"]})
    figure, axes = plt.subplots(1, len(seeds), figsize=(3.4 * len(seeds) + 0.8, 3.8), sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    for axis, seed in zip(axes, seeds):
        group = [line for line in result["lines"] if line["solved_seed"] == seed]
        best = min(group, key=lambda line: line["barrier"])
        for line in group:
            if line is not best:
                axis.plot(line["t"], line["losses"], color=MUTED, linewidth=1, alpha=0.6)
        axis.plot(best["t"], best["losses"], color="#257de0", linewidth=2)
        axis.axhline(group[0]["start"], color=INK, linewidth=0.8, linestyle=(0, (4, 3)))
        axis.set_title(f"to solved network, seed {seed}", loc="left")
        axis.set_xlabel("t (0 = stuck, 1 = solved)")
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Training loss")
    handles = [Line2D([], [], color=MUTED, alpha=0.6, label="7 other equivalent versions"),
               Line2D([], [], color="#257de0", linewidth=2, label="equivalent version with the smallest barrier"),
               Line2D([], [], color=INK, linestyle=(0, (4, 3)), label="loss at the stuck network")]
    figure.legend(handles=handles, loc="outside lower center", ncol=3)
    figure.suptitle(f"Loss along straight lines from the stuck network (seed {result['row']['seed']}) to 8 equivalent "
                    "versions of each solved network", x=0.01, ha="left")
    figures.save(figure, folder, LINE)


def draw(mlp, entries, result, folder):
    ecdf_figure(entries, folder)
    if result is not None:
        curve_figure(result, folder)
        boundary_figure(mlp, result, folder)
        line_figure(result, folder)


def report():
    part_b.guard()
    common.refuse_existing(*(FIGURES / name for name in OUTPUT_FILES))
    mlp, _ = part_c.load_part_c()
    rows_by_config = part_c_stats.load_rows()
    entries, _ = part_c_stats.build_entries(rows_by_config)
    result = part_c_stuck.analyse(mlp, rows_by_config)
    if result is not None:
        result["folder"] = part_c.SOURCE_RUNS
    draw(mlp, entries, result, FIGURES)
    print(f"figures written to {FIGURES}")


def selftest(folder):
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    mlp, _ = part_c.load_part_c()
    folder.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="made_up_", dir=folder))
    rng = np.random.default_rng(11)
    runs = folder / "runs"
    runs.mkdir()
    rows = []
    for seed in range(30):
        weights = {k: 1.5 * v for k, v in mlp.init_params(rng).items()}
        success = seed in (4, 8, 15, 21, 26)
        cost = np.arange(3, 3 * (60 + 10 * seed), 3.0)
        history = np.column_stack([cost, 0.9 - 0.2 * np.tanh(cost / 500), np.where(success, 0.99, 0.85 + 0.04 * np.tanh(cost / 300))])
        np.savez_compressed(part_c.run_path(runs, "bp", seed), history=history, history_step=1, **weights)
        rows.append(dict(config="bp", seed=str(seed), success="1" if success else "0", cost_to_target="30" if success else "",
                         cost_spent=str(int(cost[-1])), best_valid_acc=str(float(history[-1, 2])),
                         kept_train_rmse="0.3", history_rows=str(len(history)), stop_reason="patience"))
    rows_by_config = dict(bp=rows, restart=[])
    result = part_c_stuck.analyse(mlp, rows_by_config, runs)
    result["folder"] = runs
    made = part_c_stats.made_up_rows
    rng2 = np.random.default_rng(3)
    entry_rows = {c: made(c, range(30), np.where(rng2.random(30) < 0.8, np.exp(rng2.normal(np.log(s), 0.7, 30)).round() + 1, np.inf))
                  for c, s in (("bp", 20), ("ea30", 3000), ("ea200", 2500), ("ea1000", 6000))}
    entry_rows["restart"] = [r for g in range(30) for r in made(
        "restart", range(1000 + 10 * g, 1010 + 10 * g), np.where(rng2.random(10) < 0.5, np.exp(rng2.normal(np.log(40), 0.6, 10)).round() + 1, np.inf))]
    entries, _ = part_c_stats.build_entries(entry_rows)
    draw(mlp, entries, result, folder)
    check(all((folder / name).exists() for name in OUTPUT_FILES), "all four made-up figures were written")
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
