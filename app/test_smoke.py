import re
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

import runner

APP = Path(__file__).resolve().parent
ROOT = APP.parent
TABS = ["Overview", "Live comparison", "Part B", "Part C (2-2-2)", "Part D (step neurons)"]


def snapshot():
    return {str(p): p.stat().st_mtime_ns for folder in ("results", "figures") for p in (ROOT / folder).rglob("*")
            if p.is_file()}


class SmokeTest(unittest.TestCase):
    def test_every_tab_loads(self):
        at = AppTest.from_file(str(APP / "app.py"), default_timeout=120).run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual([t.label for t in at.tabs], TABS)
        self.assertEqual([w.value for w in at.warning], [])
        self.assertGreater(len(at.dataframe), 8)

    def test_live_runs_work_and_write_nothing(self):
        before = snapshot()
        at = AppTest.from_file(str(APP / "app.py"), default_timeout=120).run()
        at.button(key="live_bp").click().run()
        at.button(key="live_ea").click().run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual([e.value for e in at.error], [])
        self.assertTrue(any("times the cost" in s.value for s in at.success))
        self.assertEqual(snapshot(), before)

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
        for path in APP.glob("*.py"):
            if path.name == "test_smoke.py":
                continue
            text = path.read_text(encoding="utf-8")
            for phrase in allowed:
                text = text.replace(phrase, "")
            self.assertIsNone(forbidden.search(text), path.name)

    def test_missing_file_gives_a_message(self):
        script = "\n".join(["import sys", f"sys.path.insert(0, {str(APP)!r})", "import data, ui",
                            "data.ROOT = data.ROOT / 'does_not_exist'",
                            "ui.guard(data.read_csv, 'results/x.csv')"])
        at = AppTest.from_string(script).run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(len(at.warning), 1)
        self.assertIn("missing", at.warning[0].value)


if __name__ == "__main__":
    unittest.main()
