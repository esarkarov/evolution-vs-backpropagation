import re
import sys
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(ROOT))

from app.core import data, plots, runner  # noqa: E402

TABS = ["Overview", "Live comparison", "Part B", "Part C (2-2-2)", "Part D (step neurons)"]
MAX_DISPLAY_HEIGHT = 420


def snapshot():
    return {str(p): p.stat().st_mtime_ns for folder in ("results", "figures") for p in (ROOT / folder).rglob("*")
            if p.is_file()}


def new_app():
    return AppTest.from_file(str(APP / "app.py"), default_timeout=180).run()


def no_problems(test, at):
    test.assertEqual([e.value for e in at.exception], [])
    test.assertEqual([w.value for w in at.warning], [])


class AppTests(unittest.TestCase):
    def test_every_tab_loads(self):
        at = new_app()
        no_problems(self, at)
        self.assertEqual([t.label for t in at.tabs], TABS)
        self.assertGreaterEqual(len(at.metric), 10)
        self.assertGreaterEqual(len(at.dataframe), 5)

    def test_live_comparison_and_presets_write_nothing(self):
        before = snapshot()
        at = new_app()
        at.button(key="live_run").click().run()
        no_problems(self, at)
        self.assertTrue(any("times more" in s.value for s in at.success), [s.value for s in at.success])
        at.button(key="c_solved").click().run()
        self.assertTrue(any("reached the target" in s.value for s in at.success))
        at.button(key="c_stuck").click().run()
        self.assertTrue(any("stuck" in e.value for e in at.error), [e.value for e in at.error])
        at.button(key="d_ok").click().run()
        at.button(key="d_fail").click().run()
        no_problems(self, at)
        self.assertEqual(snapshot(), before)

    def test_results_survive_a_rerun(self):
        at = new_app()
        at.button(key="live_run").click().run()
        at.run()
        self.assertTrue(any("times more" in s.value for s in at.success))

    def test_buttons_are_disabled_while_busy(self):
        at = AppTest.from_file(str(APP / "app.py"), default_timeout=180)
        at.session_state["busy"] = True
        at.run()
        buttons = [b for b in at.button if b.key in ("live_run", "c_solved", "c_stuck", "c_run", "d_ok", "d_fail", "d_run")]
        self.assertEqual(len(buttons), 7)
        self.assertTrue(all(b.disabled for b in buttons))

    def test_timeout_shows_a_message_not_a_traceback(self):
        from app.tabs import live
        original = live.TIMEOUT
        live.TIMEOUT = 0.05
        try:
            at = new_app()
            at.button(key="live_run").click().run()
        finally:
            live.TIMEOUT = original
        self.assertEqual([e.value for e in at.exception], [])
        self.assertTrue(any("did not finish" in e.value for e in at.error))
        self.assertFalse(any("Traceback" in m.value for m in at.markdown))

    def test_worker_never_sees_test_rows(self):
        for kind, activation, hidden in (("bp", "tanh", 4), ("ea", "tanh", 4), ("bp", "tanh", 2), ("ea", "step", 4)):
            result = runner.run_job(dict(kind=kind, activation=activation, hidden=hidden, seed=0), 120)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["test_rows"], 0)

    def test_timeout_stops_the_worker(self):
        result = runner.run_job(dict(kind="ea", activation="tanh", hidden=4, seed=0), 0.05)
        self.assertTrue(result.get("timed_out"))

    def test_app_code_does_not_name_the_test_split(self):
        forbidden = re.compile(r"X_test|y_test|test_set|part_b_test\.csv")
        allowed = ("X_test=np.empty((0, 2))", "y_test=np.empty(0, dtype=train_valid[\"y_train\"].dtype)",
                   "len(module.X_test)")
        for path in APP.rglob("*.py"):
            if "tests" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            for phrase in allowed:
                text = text.replace(phrase, "")
            self.assertIsNone(forbidden.search(text), path.name)

    def test_missing_file_gives_a_message(self):
        script = "\n".join(["import sys", f"sys.path.insert(0, {str(ROOT)!r})", "from app.core import data", "from app import ui",
                            "original = data.ROOT", "data.ROOT = data.ROOT / 'does_not_exist'",
                            "try:", "    ui.guard(data.read_csv, 'results/x.csv')",
                            "finally:", "    data.ROOT = original"])
        at = AppTest.from_string(script).run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(len(at.warning), 1)
        self.assertIn("missing", at.warning[0].value)


class FigureTests(unittest.TestCase):
    def test_every_figure_is_small_and_has_labels(self):
        csv = data.read_csv
        stuck_seed = int(data.read_kv("results/part_c/part_c_stuck_summary.csv")["seed"])
        solved_seed = int(csv("results/part_c/part_c_stuck_lines.csv")[0]["solved_seed"])
        history = lambda seed: data.history(f"results/part_c/runs/bp_seed{seed}.npz")
        labels = {r["entry"]: r["label"] for r in csv("results/part_d/part_d_summary.csv")}
        run = runner.run_job(dict(kind="ea", activation="tanh", hidden=4, seed=0), 60)
        split = data.points()
        figures = [
            ("cost curve", plots.accuracy_curves({"Backpropagation": run, "EA": run}), 700),
            ("boundary", plots.boundary(run, split, "EA"), 330),
            ("part B ECDF", plots.ecdf_part_b(csv("results/part_b/part_b.csv")), 700),
            ("part C ECDF", plots.ecdf_part_c(csv("results/part_c/part_c.csv"), csv("results/part_c/part_c_groups.csv"),
                                              csv("results/part_c/part_c_summary.csv")), 600),
            ("stuck curve", plots.stuck_curve((f"Stuck run (seed {stuck_seed})", history(stuck_seed)),
                                              (f"Solved run (seed {solved_seed})", history(solved_seed))), 600),
            ("movement", plots.movement(csv("results/part_d/part_d_movement_summary.csv"), labels), 700),
        ]
        for name, figure, width in figures:
            inches_wide, inches_high = figure.get_size_inches()
            self.assertLessEqual(inches_wide, plots.MAX_WIDTH + 1e-9, name)
            self.assertLessEqual(inches_high, plots.MAX_HEIGHT + 1e-9, name)
            self.assertLessEqual(plots.displayed_pixels(figure, width)[1], MAX_DISPLAY_HEIGHT, name)
            axis = figure.axes[0]
            self.assertTrue(axis.get_title(), name)
            self.assertTrue(axis.get_xlabel() or name == "boundary", name)
            self.assertTrue(axis.get_ylabel() or name == "boundary", name)
            self.assertTrue(axis.get_legend() or figure.legends, name)

    def test_oversized_figures_are_refused(self):
        with self.assertRaises(ValueError):
            plots.new_figure(7, 3)


if __name__ == "__main__":
    unittest.main()
