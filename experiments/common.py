import os
import sys

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")

if "numpy" in sys.modules and any(os.environ.get(name) != "1" for name in THREAD_VARS):
    raise RuntimeError("import common before numpy so that the thread limits apply")
for name in THREAD_VARS:
    os.environ[name] = "1"

import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def folder(variable, default):
    path = Path(os.environ.get(variable) or default).resolve()
    if os.environ.get(variable):
        os.environ[variable] = str(path)
    return path


OUTPUT = folder("NEECAI_OUTPUT", ROOT)
SOURCE = folder("NEECAI_SOURCE", OUTPUT)
RESULTS = OUTPUT / "results"
SOURCE_RESULTS = SOURCE / "results"

FROZEN_TAG = "part-a-frozen"
FROZEN_SHA256 = {
    "project_mlp.py":
        "6c66eb001636b532295b467fb2518f7bf8d8f0b22c02933d375fdc358d43f8df",
    "project_ea.py":
        "163a66b2a011184164efa8ed19e3fb103d8007484e2a9ae4b5853846b284a098",
    "check_solution.py":
        "3504137f494fbc93129ee42f97e3bb85f9e1fa792d16480ff7392bc057cd85be",
    "moons_splits.npz":
        "72c3d991a2609d226d0d150c3b0b6a756cf77e5b8d82fba6b9bd48c7c6d4eb1e",
}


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


def has_git():
    return (ROOT / ".git").exists() and shutil.which("git") is not None


def current_commit():
    return git("rev-parse", "HEAD") if has_git() else "unavailable"


def sha256_of(path):
    content = path.read_bytes()
    if path.suffix == ".py":
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def check_hashes(root=ROOT):
    changed = [name for name, expected in FROZEN_SHA256.items()
               if not (root / name).is_file() or sha256_of(root / name) != expected]
    if changed:
        sys.exit(f"these files differ from {FROZEN_TAG} (SHA-256): {', '.join(changed)}")


def refuse_existing(*paths):
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        sys.exit("existing results are never overwritten; set NEECAI_OUTPUT to another folder. Found:\n  "
                 + "\n  ".join(existing))


def write_new(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def set_aside(path):
    if not path.exists():
        return
    number = 1
    while (target := path.with_name(f"{path.name}.unlogged{number}")).exists():
        number += 1
    path.rename(target)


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
