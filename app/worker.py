import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGET = 0.99
MAX_COST = 150_000
MODULES = {("bp", "tanh"): "project_mlp", ("ea", "tanh"): "project_ea",
           ("bp", "step"): "project_mlp_step", ("ea", "step"): "project_ea_step"}
GRID = 120


def load_modules(job, folder):
    source = np.load(ROOT / "moons_splits.npz")
    train_valid = {name: source[name] for name in ("X_train", "y_train", "X_valid", "y_valid")}
    np.savez(Path(folder) / "moons_splits.npz", **train_valid,
             X_test=np.empty((0, 2)), y_test=np.empty(0, dtype=train_valid["y_train"].dtype))
    os.chdir(folder)
    sys.path.insert(0, str(ROOT))
    module = __import__(MODULES[job["kind"], job["activation"]])
    if job["hidden"] != module.HIDn:
        module.HIDn = job["hidden"]
        if job["kind"] == "ea":
            module.individual_size = (module.INn * module.HIDn + module.HIDn
                                      + module.HIDn * module.OUTn + module.OUTn)
    module.d.close()
    os.chdir(ROOT)
    return module, train_valid


def stop_reason(history, job):
    if history[-1, 2] >= TARGET:
        return "target"
    step = 3 if job["kind"] == "bp" else 28
    return "budget" if history[-1, 0] + step > MAX_COST else "patience"


def predict(module, job, model, X):
    out = module.forward(model, X)[1] if job["kind"] == "bp" else module.forward(model, X)
    return np.argmax(out, axis=1)


def run(job):
    with tempfile.TemporaryDirectory() as folder:
        module, split = load_modules(job, folder)
        runner = module.train if job["kind"] == "bp" else module.run_ea
        started = time.perf_counter()
        model, history = runner(job["seed"])
        seconds = time.perf_counter() - started
    train_acc = float(module.accuracy(model, module.train_set))
    valid_acc = float(module.accuracy(model, module.valid_set))
    every = np.vstack([split["X_train"], split["X_valid"]])
    low, high = every.min(axis=0) - 0.4, every.max(axis=0) + 0.4
    gx, gy = np.meshgrid(np.linspace(low[0], high[0], GRID), np.linspace(low[1], high[1], GRID))
    classes = predict(module, job, model, np.column_stack([gx.ravel(), gy.ravel()])).reshape(GRID, GRID)
    return dict(ok=True, history=np.round(history, 6).tolist(), train_accuracy=train_acc,
                valid_accuracy=valid_acc, best_valid_accuracy=float(history[-1, 2]),
                success=bool(history[-1, 2] >= TARGET), stop_reason=stop_reason(history, job),
                cost=int(history[-1, 0]), rows=len(history), seconds=seconds,
                test_rows=int(len(module.X_test)),
                grid=dict(x=[float(low[0]), float(high[0])], y=[float(low[1]), float(high[1])],
                          classes=classes.tolist()))


if __name__ == "__main__":
    try:
        result = run(json.load(sys.stdin))
    except Exception as error:
        result = dict(ok=False, error=f"{type(error).__name__}: {error}")
    json.dump(result, sys.stdout)
