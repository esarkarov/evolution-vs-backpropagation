import streamlit as st

from app.core import data
from app import ui

NAMES = {"bp": "Backpropagation", "ea": "EA"}


def load():
    summary = {r["method"]: r for r in ui.csv("results/part_b/part_b_summary.csv")}
    tests = {r["method"]: r for r in ui.csv("results/part_b/part_b_test_summary.csv")}
    comparison = ui.csv("results/part_b/part_b_comparison.csv")[0]
    return summary, tests, comparison


def metrics(summary, comparison):
    bp, ea = summary["bp"], summary["ea"]
    cells = st.columns(3)
    cells[0].metric("Runs that reached the target", f"{bp['successes']}/{bp['runs']} vs {ea['successes']}/{ea['runs']}",
                    help="Backpropagation vs EA.")
    cells[1].metric("Expected running time", f"{data.number(bp['ert'], 1)} vs {data.number(ea['ert'], 1)}",
                    help="Cost units per success: backpropagation vs EA.")
    cells[2].metric("EA cost over backprop cost", f"{float(comparison['ert_ratio_ea_over_bp']):,.0f}x")


def results_table(summary, tests):
    rows = []
    for method in ("bp", "ea"):
        r, t = summary[method], tests[method]
        rows.append({"Method": NAMES[method], "Reached target": f"{r['successes']}/{r['runs']}",
                     "Expected running time (95% interval)": f"{data.number(r['ert'], 1)} ({data.interval(r['ert_ci_low'], r['ert_ci_high'], 1)})",
                     "Median cost": data.number(r["median"], 1),
                     "Test accuracy, median": data.number(t["median_test_accuracy"])})
    return rows


def details(summary, comparison):
    timing = ui.guard(ui.csv, "results/part_b/part_b_timing_summary.csv")
    st.write(f"Mann-Whitney p = {data.number(comparison['p'])}, A12 = {data.number(comparison['a12'])} "
             f"({comparison['effect']} effect); ratio interval {data.interval(comparison['ert_ratio_ci_low'], comparison['ert_ratio_ci_high'], 1)}.")
    if timing:
        ui.table([{"Method": NAMES[r["method"]], "Median wall time per run (ms)": data.number(float(r["median_seconds"]) * 1000, 1),
                   "Timing condition met": r["slow_round_condition_met"]} for r in timing])
        st.caption("Wall time is secondary. If the condition was not met, the protocol's fallback applies and wall "
                   "times are rough.")
    st.caption("Test accuracy was evaluated once by the experiment script and is read from the saved summary. "
               "Sources: results/part_b/part_b_summary.csv, part_b_comparison.csv, part_b_test_summary.csv, "
               "part_b_timing_summary.csv, part_b.csv.")
    ui.saved_image("figures/part_b/part_b_ecdf_secondary.png", ui.HALF_WIDTH)
    ui.saved_image("figures/part_b/part_b_boundaries.png", ui.HALF_WIDTH)


def show():
    st.caption("Fair comparison on the 2-4-2 network, 30 seeds per method.")
    loaded = ui.guard(load)
    if not loaded:
        return
    summary, tests, comparison = loaded
    metrics(summary, comparison)
    ui.table(results_table(summary, tests))
    runs = ui.guard(ui.csv, "results/part_b/part_b.csv")
    if runs:
        figure, text = st.columns([7, 5])
        with figure:
            ui.show_static("ecdf_part_b", runs)
            ui.larger_view("figures/part_b/part_b_ecdf.png")
        with text:
            st.caption("Each curve shows the share of runs that had reached the target by that cost. "
                       "Backpropagation gets there at far lower cost in every run.")
    with st.expander("Details"):
        details(summary, comparison)
