import os
import sys

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")

if "numpy" in sys.modules and any(os.environ.get(name) != "1" for name in THREAD_VARS):
    raise RuntimeError("import common before numpy so that the thread limits apply")
for name in THREAD_VARS:
    os.environ[name] = "1"

import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_project():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    previous = os.getcwd()
    os.chdir(ROOT)
    try:
        import project_ea
        import project_mlp
    finally:
        os.chdir(previous)
    for module in (project_mlp, project_ea):
        module.d = module.X_test = module.y_test = module.test_set = None
    return project_mlp, project_ea


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def analyse_history(history, step, target_acc, max_cost, patience_cost, min_delta):
    best_acc, progress_rmse, progress_cost, longest_gap = -1.0, np.inf, 0.0, 0.0
    for row, (cost, train_rmse, valid_acc) in enumerate(history):
        gap = cost - progress_cost
        progressed = valid_acc > best_acc
        if train_rmse < progress_rmse - min_delta:
            progress_rmse, progressed = train_rmse, True
        best_acc = max(best_acc, valid_acc)
        longest_gap = max(longest_gap, gap)
        if progressed:
            progress_cost = cost
        success = best_acc >= target_acc
        stalled = cost - progress_cost >= patience_cost
        exhausted = cost + step > max_cost
        if (success or stalled or exhausted) != (row == len(history) - 1):
            raise RuntimeError(f"history does not match the stopping rule at row {row}")
    reason = "target" if success else "budget" if exhausted else "patience"
    return dict(success=int(success), cost_to_target=int(cost) if success else "", cost_spent=int(cost),
                history_rows=len(history), best_valid_acc=float(best_acc), stop_reason=reason,
                longest_gap=int(longest_gap))


def ert(cost_spent, success):
    successes = np.sum(success)
    return np.sum(cost_spent) / successes if successes else np.inf


def bootstrap_ert(cost_spent, success, seed, resamples=10_000):
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(cost_spent), (resamples, len(cost_spent)))
    totals = np.asarray(cost_spent, float)[index].sum(axis=1)
    counts = np.asarray(success, float)[index].sum(axis=1)
    values = np.sort(np.divide(totals, counts, out=np.full(resamples, np.inf), where=counts > 0))
    return tuple(values[int(np.ceil(q * resamples)) - 1] for q in (0.025, 0.975))
