from experiments import common

import argparse
import tempfile
from pathlib import Path

import numpy as np

from experiments.part_b import figures
from experiments.part_d import run as part_d
from experiments.part_d import movement as part_d_movement
from experiments.part_d import stats as part_d_stats
from experiments.part_b.figures import GRID, INK, plt
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FIGURES = common.OUTPUT / "figures" / "part_d"
ECDF = "part_d_ecdf"
MOVEMENT = "part_d_movement"
BOUNDARY = "part_d_boundaries"
OUTPUT_FILES = [f"{name}.{suffix}" for name in (ECDF, MOVEMENT, BOUNDARY) for suffix in ("pdf", "png")]
SERIES = (("bp_step", "#257de0", "-", 2.0), ("ea_step", "#f47230", (0, (5, 1.5)), 2.0),
          ("bp_frozen", "#00b894", (0, (1, 1.2)), 2.0), ("bp_ste", "#f2a600", (0, (6, 1.5, 1, 1.5)), 2.0),
          ("tanh_bp", "#8c8c8c", "-", 1.2), ("tanh_ea", "#8c8c8c", (0, (5, 1.5)), 1.2))
SHORT = dict(bp_step="Backprop, step", ea_step="EA, step", bp_frozen="Backprop, tanh, frozen hidden (diagnostic)",
             bp_ste="Backprop, step, straight-through (bonus; tuned lr = default)", tanh_bp="Part B backprop, tanh (reference)",
             tanh_ea="Part B EA, tanh (reference)")
GRID_POINTS = 300


def ecdf_figure(rows, folder):
    figure, axis = plt.subplots(figsize=(6.8, 4.4))
    for name, color, style, width in SERIES:
        values = np.sort([float(r["best_valid_acc"]) for r in rows[name]])
        x = np.r_[values[0] - 0.01, values, 1.0]
        y = np.r_[0, np.arange(1, len(values) + 1), len(values)] / len(values)
        axis.step(x, y, where="post", color=color, linestyle=style, linewidth=width,
                  label=f"{SHORT[name]}: {sum(r['success'] == '1' for r in rows[name])}/{len(values)} reached 0.99")
    axis.axvline(part_d_stats.TARGET, color=INK, linewidth=0.8, linestyle=":")
    axis.set_ylim(0, 1.03)
    axis.set_xlabel("Kept validation accuracy")
    axis.set_ylabel("Fraction of runs at or below")
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.set_title("Step network, 2-4-2: kept validation accuracy\n(20 seeds per method, seeds 0-19)", loc="left")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, handlelength=3)
    figures.save(figure, folder, ECDF)


def movement_figure(movement, folder):
    configs = list(part_d.REPORTED)
    width = 0.8 / len(configs)
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    for i, config in enumerate(configs):
        color = next(c for n, c, *_ in SERIES if n == config)
        values = [next(m["median_l2"] for m in movement if m["config"] == config and m["group"] == g)
                  for g in part_d_movement.GROUPS]
        axis.bar(np.arange(4) + (i - (len(configs) - 1) / 2) * width, values, width, color=color, label=SHORT[config])
    axis.set_yscale("symlog", linthresh=1e-3)
    axis.set_xticks(range(4), part_d_movement.GROUPS)
    axis.set_ylabel("Median L2 distance from the start (symlog)")
    axis.set_xlabel("Weight group")
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.set_title("How far each weight group moves (20 seeds, seeds 0-19)\nEA: distance to the nearest initial member, a proxy",
                   loc="left")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    figures.save(figure, folder, MOVEMENT)


def boundary_figure(modules, runs, folder):
    sets = (modules["step"].train_set, modules["step"].valid_set)
    points = np.vstack([s[0] for s in sets])
    low, high = points.min(axis=0) - 0.35, points.max(axis=0) + 0.35
    gx, gy = np.meshgrid(np.linspace(low[0], high[0], GRID_POINTS), np.linspace(low[1], high[1], GRID_POINTS))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    fills = ListedColormap([to_rgba(figures.CLASS_COLORS[0], 0.16), to_rgba(figures.CLASS_COLORS[1], 0.16),
                            to_rgba(figures.NEITHER, 0.45)])
    figure, axes = plt.subplots(2, 2, figsize=(9.2, 7.4), layout="constrained")
    for axis, config in zip(axes.ravel(), part_d.REPORTED):
        spec = part_d.CONFIGS[config]
        weights = runs[config]
        out = (modules["ea"].forward(weights["genome"], grid) if spec["method"] == "ea"
               else modules[spec["module"]].forward(weights, grid)[1])
        axis.pcolormesh(gx, gy, figures.regions(out).reshape(gx.shape), cmap=fills, vmin=-0.5, vmax=2.5,
                        shading="nearest", rasterized=True)
        for (X, y), size, edge, lw, alpha in ((sets[0], 7, "none", 0.0, 0.55), (sets[1], 24, INK, 0.7, 1.0)):
            for label in (0, 1):
                axis.scatter(*X[y == label].T, s=size, marker=figures.CLASS_MARKERS[label], c=figures.CLASS_COLORS[label],
                             edgecolors=edge, linewidths=lw, alpha=alpha)
        axis.set_xlim(low[0], high[0])
        axis.set_ylim(low[1], high[1])
        axis.set_aspect("equal")
        axis.set_title(f"{SHORT[config]}, seed 0", loc="left", fontsize=9)
    handles = [Line2D([], [], linestyle="none", marker=figures.CLASS_MARKERS[i], color=figures.CLASS_COLORS[i],
                      label=f"class {i}") for i in (0, 1)]
    handles += [Patch(color=to_rgba(figures.CLASS_COLORS[i], 0.16), label=f"predicts class {i}") for i in (0, 1)]
    handles += [Patch(color=to_rgba(figures.NEITHER, 0.45), label="predicts neither")]
    figure.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
    figure.suptitle("Decision regions of the kept network of seed 0 for each method (small markers: training; large: validation)")
    figures.save(figure, folder, BOUNDARY)


def draw(rows, movement, modules, runs, folder):
    ecdf_figure(rows, folder)
    movement_figure(movement, folder)
    boundary_figure(modules, runs, folder)


def report():
    common.refuse_existing(*(FIGURES / name for name in OUTPUT_FILES))
    part_d.guard()
    rows = part_d_stats.load_rows()
    modules = part_d.load_part_d()
    movement_rows = part_d_movement.collect(modules, part_d.REPORTED, part_d.OFFICIAL_SEEDS, part_d.SOURCE_RUNS)
    runs = {c: part_d_movement.load_weights(c, 0, part_d.SOURCE_RUNS) for c in part_d.REPORTED}
    draw(rows, part_d_movement.summarise(movement_rows), modules, runs, FIGURES)
    print(f"figures written to {FIGURES}")


def selftest(folder):
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    modules = part_d.load_part_d()
    folder.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="made_up_", dir=folder))
    rng = np.random.default_rng(13)
    rows = {n: part_d_stats.made_up_rows(n, list(0.8 + 0.2 * rng.random(20))) for n in part_d_stats.ENTRIES}
    movement = []
    for config in part_d.REPORTED:
        for g in part_d_movement.GROUPS:
            movement.append(dict(config=config, group=g, median_l2=0.0 if g in ("Wih", "bh") and config == "bp_step" else 1.5))
    mlp = modules["step"]
    runs = {}
    for config, spec in ((c, part_d.CONFIGS[c]) for c in part_d.REPORTED):
        if spec["method"] == "bp":
            runs[config] = {k: 2 * v + rng.normal(0, 1, v.shape) for k, v in mlp.init_params(rng).items()}
        else:
            runs[config] = dict(genome=rng.normal(0, 2, part_d.INDIVIDUAL_SIZE))
    draw(rows, movement, modules, runs, folder)
    check(all((folder / name).stat().st_size > 1000 for name in OUTPUT_FILES), "three figures written as PDF and PNG from made-up data")
    print(f"part D figure code passed; made-up figures are in {folder}")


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
