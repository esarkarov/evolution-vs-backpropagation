import streamlit as st

import data
import ui

NAMES = {"bp": "Backpropagation", "ea": "EA"}


def main_table():
    summary = data.read_csv("results/part_b/part_b_summary.csv")
    rows = []
    for row in summary:
        rows.append({"Method": NAMES[row["method"]], "Success": f"{row['successes']}/{row['runs']}",
                     "ERT (cost units)": data.number(row["ert"], 1),
                     "ERT bootstrap 95%": data.interval(row["ert_ci_low"], row["ert_ci_high"], 1),
                     "Cost to target, median": data.number(row["median"], 1),
                     "Interquartile range": data.interval(row["q1"], row["q3"], 1)})
    return rows


def comparison():
    row = data.read_csv("results/part_b/part_b_comparison.csv")[0]
    return [{"EA ERT over backpropagation ERT": data.number(row["ert_ratio_ea_over_bp"], 1),
             "Bootstrap 95%": data.interval(row["ert_ratio_ci_low"], row["ert_ratio_ci_high"], 1),
             "Mann-Whitney p": data.number(row["p"]), "A12": data.number(row["a12"])}]


def test_table():
    return [{"Method": NAMES[r["method"]], "Networks": r["networks"],
             "Test accuracy, median": data.number(r["median_test_accuracy"]),
             "Test accuracy, minimum": data.number(r["min_test_accuracy"])}
            for r in data.read_csv("results/part_b/part_b_test_summary.csv")]


def timing_table():
    return [{"Method": NAMES[r["method"]], "Median wall time per run (ms)": data.number(float(r["median_seconds"]) * 1000, 1),
             "Benchmark condition met": r["slow_round_condition_met"]}
            for r in data.read_csv("results/part_b/part_b_timing_summary.csv")]


def show():
    st.header("Part B: the fair comparison on 2-4-2")
    header = ui.guard(lambda: data.read_csv("results/part_b/part_b_summary.csv")[0])
    if header:
        st.caption(f"Seeds {header['seeds']}, {header['runs']} runs per method, target validation accuracy "
                   f">= {header['target']}. Read from results/part_b/.")
    for title, function in (("Success, ERT and cost to target", main_table), ("Difference between the methods", comparison)):
        st.subheader(title)
        rows = ui.guard(function)
        if rows:
            ui.table(rows)
    st.subheader("Cost distribution")
    ui.image("figures/part_b/part_b_ecdf.png", "Share of runs that reached the target by cost (log axis).")
    st.subheader("Decision boundaries of kept networks")
    ui.image("figures/part_b/part_b_boundaries.png", "Boundaries of runs chosen by the Part B protocol.")
    st.subheader("Test accuracy, evaluated once by the experiment script")
    rows = ui.guard(test_table)
    if rows:
        ui.table(rows)
        st.caption("Read from results/part_b/part_b_test_summary.csv; the demo never evaluates the test set.")
    st.subheader("Wall time (secondary, rough)")
    rows = ui.guard(timing_table)
    if rows:
        ui.table(rows)
        st.caption("If the benchmark condition was not met, the protocol's fallback applies and wall times are rough "
                   "(results/part_b/part_b_timing_report.txt).")
