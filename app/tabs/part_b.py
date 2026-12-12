import streamlit as st

from app import ui
from app.core import data

NAMES = {"bp": "Backpropagation", "ea": "EA"}


def load():
    summary = {r["method"]: r for r in ui.csv("results/part_b/part_b_summary.csv")}
    tests = {r["method"]: r for r in ui.csv("results/part_b/part_b_test_summary.csv")}
    comparison = ui.csv("results/part_b/part_b_comparison.csv")[0]
    return summary, tests, comparison


def metrics(summary, comparison):
    bp, ea = summary["bp"], summary["ea"]
    return [("Success, backpropagation vs EA",
             f"{data.success(bp['successes'], bp['runs'])} vs {data.success(ea['successes'], ea['runs'])}"),
            ("Expected running time, backpropagation vs EA", f"{data.cost(bp['ert'])} vs {data.cost(ea['ert'])}"),
            ("EA cost over backpropagation cost", f"{data.amount(comparison['ert_ratio_ea_over_bp'])}x")]


def results_table(summary, tests):
    rows = []
    for method, name in NAMES.items():
        r = summary[method]
        rows.append({"Method": name, "Success": data.success(r["successes"], r["runs"]),
                     "Expected running time (95% interval)":
                         f"{data.cost(r['ert'])} ({data.interval(r['ert_ci_low'], r['ert_ci_high'])})",
                     "Median cost": data.amount(r["median"]),
                     "Median test accuracy": data.number(tests[method]["median_test_accuracy"])})
    return rows


def test_sentence(comparison):
    return (f"A random backpropagation run is cheaper than a random EA run in {float(comparison['a12']) * 100:.0f}% of "
            f"pairs (A12 = {data.number(comparison['a12'])}, a {comparison['effect']} effect). If the two methods "
            f"cost the same, a difference like this would be very unlikely (Mann-Whitney p = {data.number(comparison['p'])}).")


def timing_sentence():
    timing = {r["method"]: r for r in ui.csv("results/part_b/part_b_timing_summary.csv")}
    times = {method: f"{data.amount(float(r['median_seconds']) * 1000)} ms" for method, r in timing.items()}
    text = f"Median wall time per run: {times['bp']} for backpropagation and {times['ea']} for the EA."
    if any(r["slow_round_condition_met"] != "True" for r in timing.values()):
        text += (" Wall times are approximate because the timing benchmark was not stable enough to meet the "
                 "protocol's condition.")
    return text


def show():
    ui.statement("On the 2-4-2 network both methods always succeed, but backpropagation is far cheaper.")
    loaded = ui.guard(load)
    if not loaded:
        return
    summary, tests, comparison = loaded
    ui.headline(metrics(summary, comparison))
    ui.table(results_table(summary, tests))
    runs = ui.guard(ui.csv, "results/part_b/part_b.csv")
    if runs:
        ui.show_static("ecdf_part_b", runs)
        st.caption("How to read it: each curve shows the share of runs that had reached the target by that cost, so "
                   "further left is cheaper.")
    st.markdown(test_sentence(comparison))
    with ui.more_details():
        st.markdown(f"The cost ratio has a 95% interval of "
                    f"{data.interval(comparison['ert_ratio_ci_low'], comparison['ert_ratio_ci_high'], data.amount)}.")
        text = ui.guard(timing_sentence)
        if text:
            st.markdown(text)
        st.markdown("Decision boundaries of the median successful network of each method:")
        ui.saved_image("figures/part_b/part_b_boundaries.png")
