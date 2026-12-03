"""NEECAI final project: self-check for your implementations.

    python check_solution.py mlp     checks project_mlp.py (gradients and train)
    python check_solution.py ea      checks project_ea.py  (run_ea)
    python check_solution.py         checks both

Passing these checks means your code has the right interface, computes correct gradients, learns something,
is reproducible and does not touch the test set. It does NOT mean your results are good: that is the project.
Run it from the folder that holds moons_splits.npz and your two files."""
import sys, time, importlib
import numpy as np

PASSED, FAILED = "  ok   ", "  FAIL "
failures = 0


def report(ok, message, detail=""):
    global failures
    failures += not ok
    print((PASSED if ok else FAILED) + message + (f"\n         {detail}" if detail and not ok else ""))
    return ok


class TestSetTouched(Exception):
    pass


class Poison:
    """Stands in for the test set while your training code runs: any use of it raises TestSetTouched."""
    def _boom(self, *a, **k):
        raise TestSetTouched("the TEST set was used during training; use only train and valid there")
    __getitem__ = __iter__ = __len__ = __array__ = __getattr__ = _boom
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __matmul__ = __rmatmul__ = __eq__ = _boom


def run_without_test_set(module, fn, *args, **kwargs):
    """Calls fn with the module's test set replaced by Poison, then puts the real test set back."""
    saved = module.X_test, module.y_test, module.test_set
    module.X_test, module.y_test, module.test_set = Poison(), Poison(), Poison()
    try:
        t0 = time.time()
        out = fn(*args, **kwargs)
        return out, time.time() - t0
    finally:
        module.X_test, module.y_test, module.test_set = saved


def check_data(m):
    report(len(m.X_train) == 600 and len(m.X_valid) == 200 and len(m.X_test) == 200,
           "data: 600 / 200 / 200 points loaded from moons_splits.npz",
           f"got {len(m.X_train)} / {len(m.X_valid)} / {len(m.X_test)}: use the moons_splits.npz you were given")


def check_history(history, label):
    h = np.asarray(history, dtype=float)
    ok = report(h.ndim == 2 and h.shape[1] == 3 and len(h) >= 2,
                f"{label}: history is an array with one row per step and 3 columns",
                f"got shape {h.shape}; expected (steps, 3): [cost so far, train RMSE, valid accuracy]")
    if not ok:
        return None
    report(np.all(np.isfinite(h)), f"{label}: history has no NaN or inf")
    report(np.all(np.diff(h[:, 0]) > 0), f"{label}: cost (column 0) increases at every step",
           "column 0 must be the cumulative cost, not the step number or the cost of one step")
    report(np.all((h[:, 2] >= 0) & (h[:, 2] <= 1)), f"{label}: valid accuracy (column 2) is between 0 and 1")
    return h


# ---------------------------------------------------------------- MLP
def check_mlp():
    print("\n== project_mlp.py ==")
    m = importlib.import_module("project_mlp")
    check_data(m)
    rng = np.random.default_rng(123)
    P = m.init_params(rng)
    H, O = m.forward(P, m.X_train)
    report(H.shape == (600, m.HIDn) and O.shape == (600, 2), f"forward: shapes (600, {m.HIDn}) and (600, 2)")
    r0 = m.rmse(P, m.train_set)
    report(0.7 < r0 < 1.3, f"a fresh network has RMSE near 1 (got {r0:.3f})",
           "outputs of a fresh network should be near 0 against ±1 targets")

    # gradient check against central finite differences
    try:
        X, T = m.X_train[:50], m.targets(m.y_train[:50])
        G = m.gradients(P, X, T)
    except NotImplementedError as e:
        report(False, "gradients() runs", str(e)); return
    ok = report(isinstance(G, dict) and set(G) == set(P) and all(np.shape(G[k]) == P[k].shape for k in P),
                "gradients(): a dict with the keys and shapes of P",
                f"expected keys {sorted(P)} with shapes {[P[k].shape for k in sorted(P)]}")
    if ok:
        loss = lambda Q: np.mean((m.forward(Q, X)[1] - T) ** 2)
        num, ana = [], []
        for k in P:
            for idx in np.ndindex(P[k].shape):
                Qp = {a: b.copy() for a, b in P.items()}; Qp[k][idx] += 1e-6
                Qm = {a: b.copy() for a, b in P.items()}; Qm[k][idx] -= 1e-6
                num.append((loss(Qp) - loss(Qm)) / 2e-6); ana.append(G[k][idx])
        num, ana = np.array(num), np.array(ana)
        rel = np.max(np.abs(num - ana)) / max(np.max(np.abs(num)), 1e-12)
        report(rel < 1e-5, f"gradients() match finite differences (relative error {rel:.1e}, needs < 1e-5)",
               "check the factor 2/(n*OUTn), the tanh derivatives and the transposes; "
               "ratio analytic/numerical, first parameters: " + str(np.round(ana[:4] / np.where(num[:4] == 0, 1, num[:4]), 3)))

    # training
    try:
        (Pb, hist), secs = run_without_test_set(m, m.train, seed=0)
    except NotImplementedError as e:
        report(False, "train() runs", str(e)); return
    except TestSetTouched as e:
        report(False, "train() does not use the test set", str(e)); return
    report(True, f"train(seed=0) runs without touching the test set ({secs:.1f} s)")
    report(isinstance(Pb, dict) and set(Pb) == set(P), "train(): returns a parameter dict like init_params()")
    h = check_history(hist, "train()")
    va = m.accuracy(Pb, m.valid_set)
    report(va >= 0.80, f"train(): the returned network learned something (valid accuracy {va:.3f}, needs >= 0.80)",
           "a straight line already gets about 0.85; check the learning rate and the update sign")
    (Pb2, _), _ = run_without_test_set(m, m.train, seed=0)
    report(all(np.array_equal(Pb[k], Pb2[k]) for k in Pb), "train(): same seed gives the same network",
           "use np.random.default_rng(seed) for every random choice, never np.random.* or a fixed global generator")


# ---------------------------------------------------------------- EA
def check_ea():
    print("\n== project_ea.py ==")
    m = importlib.import_module("project_ea")
    check_data(m)
    n = m.INn * m.HIDn + m.HIDn + m.HIDn * m.OUTn + m.OUTn
    report(m.individual_size == n, f"individual_size = {n} for a 2-{m.HIDn}-2 network")
    w = np.random.default_rng(1).normal(0, 1, m.individual_size)
    report(m.forward(w, m.X_train).shape == (600, 2), "forward: outputs of shape (600, 2)")

    try:
        (best, hist), secs = run_without_test_set(m, m.run_ea, seed=0)
    except NotImplementedError as e:
        report(False, "run_ea() runs", str(e)); return
    except TestSetTouched as e:
        report(False, "run_ea() does not use the test set", str(e)); return
    report(True, f"run_ea(seed=0) runs without touching the test set ({secs:.1f} s)")
    best = np.asarray(best, dtype=float)
    report(best.shape == (m.individual_size,) and np.all(np.isfinite(best)),
           f"run_ea(): returns one genome of {m.individual_size} finite numbers", f"got shape {best.shape}")
    h = check_history(hist, "run_ea()")
    if h is not None:
        report(h[-1, 1] < h[0, 1], f"run_ea(): the best train RMSE improved ({h[0, 1]:.3f} -> {h[-1, 1]:.3f})")
        report(h[0, 0] >= 2, "run_ea(): cost counts every fitness evaluation (at least the first population)",
               "column 0 of the first row should already include the evaluations of the initial population")
    va = m.accuracy(best, m.valid_set)
    report(va >= 0.80, f"run_ea(): the returned genome learned something (valid accuracy {va:.3f}, needs >= 0.80)")
    (best2, _), _ = run_without_test_set(m, m.run_ea, seed=0)
    report(np.array_equal(best, np.asarray(best2, dtype=float)), "run_ea(): same seed gives the same genome",
           "use np.random.default_rng(seed) for every random choice, never np.random.* or a fixed global generator")


if __name__ == "__main__":
    which = sys.argv[1:] or ["mlp", "ea"]
    for w in which:
        try:
            {"mlp": check_mlp, "ea": check_ea}[w]()
        except KeyError:
            print(f"unknown part '{w}': use mlp or ea"); failures += 1
        except Exception as e:                       # a crash in the student's code is a failed check, not a crash here
            report(False, f"{w}: the code raised {type(e).__name__}", str(e))
    print(f"\n{'All checks passed.' if failures == 0 else f'{failures} check(s) failed.'}")
    sys.exit(1 if failures else 0)
