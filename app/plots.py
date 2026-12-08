import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"Backpropagation": "#1f77b4", "EA": "#d95f02"}
CLASS_COLORS = ["#cfe3f5", "#fbd9c0"]


def accuracy_curves(runs):
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    for name, result in runs.items():
        history = np.array(result["history"])
        axis.step(history[:, 0], history[:, 2], where="post", label=name, color=COLORS.get(name))
    axis.axhline(0.99, color="grey", linestyle="--", linewidth=1, label="target 0.99")
    axis.set_xscale("log")
    axis.set_xlabel("cost units (log scale)")
    axis.set_ylabel("best validation accuracy")
    axis.legend(loc="lower right")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    return figure


def boundary(result, split, title):
    grid = result["grid"]
    classes = np.array(grid["classes"])
    xs = np.linspace(*grid["x"], classes.shape[1])
    ys = np.linspace(*grid["y"], classes.shape[0])
    figure, axis = plt.subplots(figsize=(4.2, 3.6))
    axis.contourf(xs, ys, classes, levels=[-0.5, 0.5, 1.5], colors=CLASS_COLORS)
    for label, color in ((0, "#1f77b4"), (1, "#d95f02")):
        mask = split["y_train"] == label
        axis.scatter(*split["X_train"][mask].T, s=8, color=color, label=f"train, class {label}")
        mask = split["y_valid"] == label
        axis.scatter(*split["X_valid"][mask].T, s=26, marker="^", color=color, edgecolor="black",
                     linewidth=0.5, label=f"validation, class {label}")
    axis.set_title(title, fontsize=10)
    axis.legend(fontsize=6, loc="best")
    figure.tight_layout()
    return figure
