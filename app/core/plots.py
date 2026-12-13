import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

MAX_WIDTH, MAX_HEIGHT, DPI = 6.5, 3.8, 300
BACKPROP, EA = "#1f77b4", "#d95f02"
LIGHT_EA, DARK_EA = "#fdae6b", "#8c3b00"
CLASSES = ("#00b894", "#6a4ce2")
CLASS_AREAS = ("#d6f3ec", "#e6e1f9")
PADDING = 24

plt.rcParams.update({
    "figure.dpi": DPI, "savefig.dpi": DPI, "figure.facecolor": "white", "axes.facecolor": "white",
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": True,
    "legend.framealpha": 0.95, "legend.edgecolor": "#cccccc",
    "figure.constrained_layout.w_pad": 0.12, "figure.constrained_layout.h_pad": 0.12,
})


def new_figure(width=MAX_WIDTH, height=MAX_HEIGHT, columns=1):
    if width > MAX_WIDTH + 1e-9 or height > MAX_HEIGHT + 1e-9:
        raise ValueError(f"figure size {width} x {height} in exceeds {MAX_WIDTH} x {MAX_HEIGHT} in")
    return plt.subplots(1, columns, figsize=(width, height), layout="constrained")


def to_png(figure):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=DPI)
    plt.close(figure)
    return buffer.getvalue()


def padded_png(path):
    image = Image.open(path).convert("RGBA")
    canvas = Image.new("RGBA", (image.width + 2 * PADDING, image.height + 2 * PADDING), "white")
    canvas.alpha_composite(image, (PADDING, PADDING))
    buffer = io.BytesIO()
    canvas.convert("RGB").save(buffer, format="png")
    return buffer.getvalue()


def accuracy_curves(runs, target):
    figure, axis = new_figure()
    for name, result in runs.items():
        history = np.array(result["history"])
        axis.step(history[:, 0], history[:, 2], where="post", label=name, color=BACKPROP if name == "Backpropagation" else EA,
                  linewidth=2)
    axis.axhline(target, color="grey", linestyle="--", linewidth=1, label=f"target {target}")
    axis.set_xscale("log")
    axis.set_title("Validation accuracy against cost")
    axis.set_xlabel("cost (passes over the training set, log scale)")
    axis.set_ylabel("best validation accuracy")
    axis.legend(loc="lower right")
    return figure


def boundary(results, split):
    figure, axes = new_figure(MAX_WIDTH if len(results) > 1 else 3.9, columns=len(results))
    for axis, (title, result) in zip(np.atleast_1d(axes), results.items()):
        grid = result["grid"]
        classes = np.array(grid["classes"])
        xs = np.linspace(*grid["x"], classes.shape[1])
        ys = np.linspace(*grid["y"], classes.shape[0])
        axis.contourf(xs, ys, classes, levels=[-0.5, 0.5, 1.5], colors=CLASS_AREAS)
        for label, color in enumerate(CLASSES):
            mask = split["y_train"] == label
            axis.scatter(*split["X_train"][mask].T, s=6, color=color)
            mask = split["y_valid"] == label
            axis.scatter(*split["X_valid"][mask].T, s=18, marker="^", color=color, edgecolor="black", linewidth=0.4)
        axis.set_title(title)
        axis.set_xlabel("x1")
        axis.set_ylabel("x2")
        axis.grid(False)
    handles = [plt.Line2D([], [], marker="s", linestyle="", color=color, markersize=7, label=f"class {label}")
               for label, color in enumerate(CLASSES)]
    handles += [plt.Line2D([], [], marker="o", linestyle="", color="grey", markersize=4, label="train"),
                plt.Line2D([], [], marker="^", linestyle="", color="grey", markeredgecolor="black", markersize=6,
                           label="validation")]
    figure.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=8, columnspacing=1, handletextpad=0.3)
    return figure


def _steps(axis, costs, total, **style):
    costs = np.sort(np.array(costs, dtype=float))
    if not len(costs):
        axis.plot([], [], **style)
        return
    x = np.concatenate([[costs[0]], costs])
    y = np.concatenate([[0], np.arange(1, len(costs) + 1) / total])
    axis.step(x, y, where="post", **style)


def ecdf_part_b(rows):
    figure, axis = new_figure()
    series = []
    for method, name, color in (("bp", "Backpropagation", BACKPROP), ("ea", "EA", EA)):
        mine = [r for r in rows if r["method"] == method and r["status"] == "ok"]
        series.append((name, color, [float(r["cost_to_target"]) for r in mine if r["cost_to_target"]], len(mine)))
    limit = max(max(costs, default=0) for _, _, costs, _ in series) * 1.3
    for name, color, costs, total in series:
        _steps(axis, costs, total, color=color, linewidth=2, label=f"{name} ({len(costs)}/{total})")
        if costs:
            axis.hlines(len(costs) / total, max(costs), limit, color=color, linewidth=2)
    axis.set_xscale("log")
    axis.set_xlim(left=5, right=limit)
    axis.set_ylim(0, 1.03)
    axis.set_title("Cost to reach the target, 2-4-2")
    axis.set_xlabel("cost (passes over the training set, log scale)")
    axis.set_ylabel("fraction of runs at the target")
    axis.legend(loc="center", bbox_to_anchor=(0.38, 0.45), fontsize=8, title="runs reaching the target", title_fontsize=8)
    return figure


PART_C_STYLES = {"bp": ("Backprop, single run", BACKPROP, "-"), "ea30": ("EA, population 30", LIGHT_EA, "-"),
                 "ea200": ("EA, population 200", EA, "-"), "ea1000": ("EA, population 1000", DARK_EA, "-"),
                 "restart_first": ("Backprop, 10 restarts", BACKPROP, "--")}


def ecdf_part_c(runs, groups, summary):
    figure, axis = new_figure()
    counts = {r["entry"]: (r["successes"], r["units"]) for r in summary}
    series = []
    for entry, (name, color, line) in PART_C_STYLES.items():
        if entry == "restart_first":
            costs = [float(g["first_success_cost"]) for g in groups if g["success"] == "True"]
            total = len(groups)
        else:
            mine = [r for r in runs if r["config"] == entry and r["status"] == "ok"]
            costs = [float(r["cost_to_target"]) for r in mine if r["cost_to_target"]]
            total = len(mine)
        successes, units = counts.get(entry, (len(costs), total))
        series.append((f"{name} ({successes}/{units})", color, line, costs, total))
    limit = max(max(costs, default=0) for _, _, _, costs, _ in series) * 1.2
    for label, color, line, costs, total in series:
        _steps(axis, costs, total, color=color, linestyle=line, linewidth=2, label=label)
        if costs:
            axis.hlines(len(costs) / total, max(costs), limit, color=color, linestyle=line, linewidth=2)
    axis.set_xscale("log")
    axis.set_xlim(left=300, right=limit)
    axis.set_ylim(0, 1.03)
    axis.set_title("Cost to reach the target, 2-2-2")
    axis.set_xlabel("cost (passes over the training set, log scale)")
    axis.set_ylabel("fraction of runs (or groups) at the target")
    axis.legend(loc="upper left", fontsize=8)
    return figure


def stuck_curve(stuck, solved, target):
    figure, axis = new_figure()
    for (label, history), line in ((stuck, "-"), (solved, "--")):
        history = np.array(history)
        axis.step(history[:, 0], history[:, 2], where="post", color=BACKPROP, linestyle=line, linewidth=2, label=label)
    axis.axhline(target, color="grey", linestyle=":", linewidth=1, label=f"target {target}")
    axis.set_xscale("log")
    axis.set_title("Backpropagation on 2-2-2: a stuck run and a solved run")
    axis.set_xlabel("cost (passes over the training set, log scale)")
    axis.set_ylabel("best validation accuracy")
    axis.legend(loc="lower right")
    return figure


WEIGHT_GROUPS = {"Wih": "input to hidden weights (Wih)", "bh": "hidden biases (bh)",
                 "Who": "hidden to output weights (Who)", "bo": "output biases (bo)"}


def movement(rows):
    figure, axis = new_figure(height=3.4)
    positions = np.arange(len(WEIGHT_GROUPS))
    for config, name, color, offset in (("bp_step", "Backpropagation", BACKPROP, -0.2), ("ea_step", "EA", EA, 0.2)):
        mine = {r["group"]: float(r["median_l2"]) for r in rows if r["config"] == config}
        values = [mine[group] for group in WEIGHT_GROUPS]
        axis.barh(positions + offset, values, 0.36, color=color, label=name)
        for position, value in zip(positions + offset, values):
            axis.annotate(f"{value:.1f}" if value else "0, never changes", (value, position), xytext=(4, 0),
                          textcoords="offset points", va="center", fontsize=9)
    axis.set_yticks(positions, list(WEIGHT_GROUPS.values()))
    axis.invert_yaxis()
    axis.grid(False, axis="y")
    axis.margins(x=0.1)
    axis.set_title("How far each weight group moves from its start")
    axis.set_xlabel("median distance from the start")
    axis.set_ylabel("weight group")
    figure.legend(*axis.get_legend_handles_labels(), loc="outside lower center", ncol=2)
    return figure
