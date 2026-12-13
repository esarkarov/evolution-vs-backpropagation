import io
import re
import sys
import tomllib
import unittest
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(ROOT))

from app import ui  # noqa: E402
from app.core import data, plots, runner  # noqa: E402

TABS = ["Overview", "Live comparison", "Part B", "Part C (2-2-2)", "Part D (step neurons)", "Conclusion"]
MAX_DISPLAY_HEIGHT = 420


def snapshot():
    return {str(p): p.stat().st_mtime_ns for folder in ("results", "figures") for p in (ROOT / folder).rglob("*")
            if p.is_file()}


def new_app():
    return AppTest.from_file(str(APP / "app.py"), default_timeout=180).run()


def press(at, panel, example=None):
    if example:
        radio = at.radio(key=f"{panel}_example")
        radio.set_value(next(option for option in radio.options if option.startswith(example))).run()
    return at.button(key=f"{panel}_run").click().run()


def no_problems(test, at):
    test.assertEqual([e.value for e in at.exception], [])
    test.assertEqual([w.value for w in at.warning], [])


class AppTests(unittest.TestCase):
    def test_every_tab_loads(self):
        at = new_app()
        no_problems(self, at)
        self.assertEqual([t.label for t in at.tabs], TABS)
        self.assertEqual(len(at.metric), 15)
        self.assertGreaterEqual(len(at.table), 8)

    def test_expanders_and_sources_are_not_repeated(self):
        at = new_app()
        at.button(key="live_run").click().run()
        for tab in at.tabs:
            labels = [e.label for e in tab.expander]
            expected = {"Overview": ["More details", "Where do these numbers come from?"], "Conclusion": []}.get(
                tab.label, ["More details"])
            self.assertEqual(labels, expected, tab.label)
            for expander in tab.expander:
                self.assertEqual(len(expander.expander), 0, tab.label)
        texts = [element.value for element in [*at.markdown, *at.caption]]
        self.assertFalse(any("Sources:" in text for text in texts))

    def test_numbers_match_the_saved_files(self):
        at = new_app()
        values = [m.value for m in at.metric]
        for expected in ("364x", "17.2 vs 6,262.8", "0/20", "13/20", "20/20"):
            self.assertIn(expected, values)
        shown = " ".join(m.value for m in at.markdown)
        self.assertIn("2.44e-10", shown)
        tables = " ".join(t.value.to_string() for t in at.table)
        self.assertIn("13/20 (41 to 85%)", tables)
        self.assertIn("init_params", tables)
        for expected in ("17.2 (15.0 to 19.5)", "6,262.8 (3,398.4 to 10,696.1)", "306,708.0", "127,399.1", "32,149.2",
                         "17.4", "3,693.8"):
            self.assertIn(expected, tables)
        medians = [row for t in at.table if "Median cost" in t.value for row in t.value["Median cost"]]
        self.assertEqual(medians, ["16.5", "3,656"])
        for absent in ("`", "19.0", "4,115"):
            self.assertNotIn(absent, tables)

    def test_conclusion_numbers_match_the_saved_files(self):
        tanh = {r["method"]: r for r in data.read_csv("results/part_b/part_b_summary.csv")}
        ratio = float(data.read_csv("results/part_b/part_b_comparison.csv")[0]["ert_ratio_ea_over_bp"])
        small = {r["entry"]: r for r in data.read_csv("results/part_c/part_c_summary.csv")}
        step = {r["entry"]: r for r in data.read_csv("results/part_d/part_d_summary.csv")}
        share = lambda r: f"{r['successes']}/{r.get('units') or r['runs']}"
        cost = lambda r: f"{float(r['ert']):,.1f}"
        times = f"{ratio:,.0f}"
        runs, small_runs, step_runs = tanh["bp"]["runs"], small["bp"]["units"], step["ea_step"]["runs"]
        restarts, population = small["restart_all"]["seeds"].split()[-1], small["ea1000"]["label"].split()[-1]
        good_bp, good_ea = step["bp_step"]["successes"], step["ea_step"]["successes"]
        at = new_app()
        tab = next(t for t in at.tabs if t.label == "Conclusion")
        self.assertEqual((len(tab.table), len(tab.expander), len(tab.metric), len(tab.get("image"))), (1, 0, 0, 0))
        rows = tab.table[0].value
        self.assertEqual(list(rows.columns), ["Case", "Backpropagation", "Evolutionary algorithm", "Reading"])
        self.assertEqual(rows.values.tolist(), [
            [f"Standard network (Part B, {runs} seeds)",
             f"{share(tanh['bp'])}, expected running time {cost(tanh['bp'])}",
             f"{share(tanh['ea'])}, expected running time {cost(tanh['ea'])}",
             f"Backpropagation is {times} times cheaper."],
            [f"Harder 2-2-2 network (Part C, {small_runs} seeds)",
             f"Single run: {share(small['bp'])}. With {restarts} restarts: {share(small['restart_all'])}, expected "
             f"running time {cost(small['restart_all'])} if all {restarts} run, {cost(small['restart_first'])} if "
             "stopped at first success",
             f"Population {population}: {share(small['ea1000'])}, expected running time {cost(small['ea1000'])}",
             "Which is cheaper depends on how restart cost is counted."],
            [f"Step neurons (Part D, {step_runs} seeds)", share(step["bp_step"]),
             f"{share(step['ea_step'])}, expected running time {cost(step['ea_step'])}",
             "Only the evolutionary algorithm can train the hidden layer."]])
        self.assertEqual([m.value for m in tab.markdown], [
            "##### When would we choose evolution over backpropagation, and at what cost?",
            "**What we measured**",
            "Choose backpropagation when the gradient is cheap and reliable: on the standard network it was "
            f"{times} times cheaper and equally accurate.",
            "Consider evolution when there is no usable gradient: with step neurons backpropagation succeeded "
            f"{good_bp} times in {step_runs} and the evolutionary algorithm {good_ea} times in {step_runs}.",
            f"The cost: far more computing ({times} times on the standard network) and no guarantee of success "
            f"({good_ea} out of {step_runs}). On the harder network, backpropagation with restarts reached "
            f"{small['restart_all']['successes']} out of {small['restart_all']['units']}, so evolution is not always "
            "the only option.",
            f"Limits: two small networks (2-4-2 and 2-2-2) on one dataset, {runs} seeds per method "
            f"({step_runs} in Part D)."])

    def test_figures_can_fill_the_screen(self):
        at = new_app()
        at.button(key="live_run").click().run()
        self.assertEqual(len(at.get("image")), 7)
        source = (APP / "ui.py").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"st\.image\((.*)\)", source), ['png, width="stretch"'])
        for path in (APP / "tabs").glob("*.py"):
            self.assertNotIn("st.image", path.read_text(encoding="utf-8"), path.name)

    def test_seed_box_only_for_choose_a_seed(self):
        at = new_app()
        boxes = lambda: {n.key for n in at.number_input}
        self.assertEqual(boxes(), {"live_seed"})
        for panel in ("c", "d"):
            at.radio(key=f"{panel}_example").set_value("Choose a seed").run()
            self.assertIn(f"{panel}_seed", boxes())
        at.number_input(key="d_seed").set_value(2).run()
        press(at, "d")
        no_problems(self, at)
        self.assertTrue(any("Seed 2 reached the target" in s.value for s in at.success))

    def test_live_comparison_and_presets_write_nothing(self):
        before = snapshot()
        at = new_app()
        at.button(key="live_run").click().run()
        no_problems(self, at)
        self.assertTrue(any("times as much" in s.value for s in at.success), [s.value for s in at.success])
        press(at, "c", "Solved example")
        self.assertTrue(any("Seed 13 reached the target" in s.value for s in at.success))
        press(at, "c", "Stuck example")
        self.assertTrue(any("Seed 0 is stuck" in e.value for e in at.error), [e.value for e in at.error])
        press(at, "d", "Succeeding example")
        self.assertTrue(any("Seed 0 reached the target" in s.value for s in at.success))
        press(at, "d", "Failing example")
        self.assertTrue(any("Seed 1 failed" in e.value for e in at.error), [e.value for e in at.error])
        no_problems(self, at)
        self.assertEqual(snapshot(), before)

    def test_results_survive_a_rerun(self):
        at = new_app()
        at.button(key="live_run").click().run()
        at.run()
        self.assertTrue(any("times as much" in s.value for s in at.success))

    def test_buttons_are_disabled_while_busy(self):
        at = AppTest.from_file(str(APP / "app.py"), default_timeout=180)
        at.session_state["busy"] = True
        at.run()
        buttons = [b for b in at.button if b.key in ("live_run", "c_run", "d_run")]
        self.assertEqual(len(buttons), 3)
        self.assertTrue(all(b.disabled for b in [*buttons, *at.radio, *at.number_input]))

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


class ConfigTests(unittest.TestCase):
    def test_menu_and_both_themes_are_available(self):
        config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
        self.assertNotEqual(config.get("client", {}).get("toolbarMode", "auto"), "minimal")
        self.assertEqual(set(config.get("theme", {})) - {"light", "dark"}, set())


class FigureTests(unittest.TestCase):
    def test_saved_figure_is_padded_on_white(self):
        source = ROOT / "figures" / "part_b" / "part_b_boundaries.png"
        with Image.open(source) as image, Image.open(io.BytesIO(plots.padded_png(source))) as padded:
            self.assertEqual(padded.size, (image.width + 2 * plots.PADDING, image.height + 2 * plots.PADDING))
            self.assertEqual((padded.mode, padded.getpixel((0, 0))), ("RGB", (255, 255, 255)))

    def test_every_figure_is_small_and_has_labels(self):
        csv = data.read_csv
        stuck_seed = int(data.read_kv("results/part_c/part_c_stuck_summary.csv")["seed"])
        solved_seed = int(csv("results/part_c/part_c_stuck_lines.csv")[0]["solved_seed"])
        history = lambda seed: data.history(f"results/part_c/runs/bp_seed{seed}.npz")
        run = runner.run_job(dict(kind="ea", activation="tanh", hidden=4, seed=0), 60)
        split = data.points()
        figures = [
            ("cost curve", plots.accuracy_curves({"Backpropagation": run, "EA": run}, 0.99)),
            ("boundary", plots.boundary({"EA": run}, split)),
            ("boundary pair", plots.boundary({"Backpropagation": run, "EA": run}, split)),
            ("part B ECDF", plots.ecdf_part_b(csv("results/part_b/part_b.csv"))),
            ("part C ECDF", plots.ecdf_part_c(csv("results/part_c/part_c.csv"), csv("results/part_c/part_c_groups.csv"),
                                              csv("results/part_c/part_c_summary.csv"))),
            ("stuck curve", plots.stuck_curve((f"Stuck run (seed {stuck_seed})", history(stuck_seed)),
                                              (f"Solved run (seed {solved_seed})", history(solved_seed)), 0.99)),
            ("movement", plots.movement(csv("results/part_d/part_d_movement_summary.csv"))),
        ]
        for name, figure in figures:
            inches_wide, inches_high = figure.get_size_inches()
            self.assertLessEqual(inches_wide, plots.MAX_WIDTH + 1e-9, name)
            self.assertLessEqual(inches_high, plots.MAX_HEIGHT + 1e-9, name)
            self.assertLessEqual(inches_high * ui.PIXELS_PER_INCH, MAX_DISPLAY_HEIGHT, name)
            axis = figure.axes[0]
            self.assertTrue(axis.get_title(), name)
            self.assertTrue(axis.get_xlabel(), name)
            self.assertTrue(axis.get_ylabel(), name)
            self.assertTrue(axis.get_legend() or figure.legends, name)

    def test_oversized_figures_are_refused(self):
        with self.assertRaises(ValueError):
            plots.new_figure(7, 3)


if __name__ == "__main__":
    unittest.main()
