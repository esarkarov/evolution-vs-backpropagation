import streamlit as st

import data
import ui

SOURCES = [
    ("Tuning", "python -m experiments.tuning.run", "results/tuning/tuning_summary.csv"),
    ("Part B", "python -m experiments.part_b.stats", "results/part_b/part_b_summary.csv, part_b_comparison.csv"),
    ("Part B test accuracy", "python -m experiments.part_b.test_eval", "results/part_b/part_b_test_summary.csv"),
    ("Part C", "python -m experiments.part_c.stats", "results/part_c/part_c_summary.csv, part_c_comparison.csv"),
    ("Part C stuck run", "python -m experiments.part_c.stuck_run", "results/part_c/part_c_stuck_summary.csv, part_c_stuck_lines.csv"),
    ("Part D", "python -m experiments.part_d.stats", "results/part_d/part_d_summary.csv, part_d_movement_summary.csv"),
    ("Part D test accuracy", "python -m experiments.part_d.test_eval", "results/part_d/part_d_test_summary.csv"),
]


def winners():
    rows = data.read_csv("results/tuning/tuning_summary.csv")
    out = []
    for method, name in (("bp", "Backpropagation"), ("ea", "EA")):
        row = data.find(rows, method=method, phase="final", winner=1)
        out.append({"Method": name, "Tuned setting": row["config_id"], "Successes": f"{row['successes']}/{row['runs']}",
                    "ERT (cost units)": data.number(row["ert"], 1)})
    return out


def show():
    st.header("Evolution vs backpropagation")
    st.markdown("**Question.** On a small 2-H-2 tanh network trained on `make_moons`, which method reaches a good "
                "network more cheaply, and how reliably: backpropagation or an evolutionary algorithm (EA)? "
                "Both are implemented from scratch in NumPy.")
    st.subheader("The two methods")
    parsed = ui.guard(data.methods_table)
    if parsed:
        header, body, notes = parsed
        ui.table([{(header[i] or "Aspect"): cell for i, cell in enumerate(row)} for row in body])
        for note in notes:
            st.markdown(note)
    st.subheader("What cost means")
    st.markdown("Cost counts passes over the training set, so the two methods are measured on one scale: "
                "one fitness evaluation costs 1, one backpropagation epoch costs 3.")
    st.subheader("Tuned settings used in the live runs")
    tuned = ui.guard(winners)
    if tuned:
        ui.table(tuned)
        st.caption("Final selection by ERT. Read from results/tuning/tuning_summary.csv; protocol in docs/protocols/tuning.md.")
    st.subheader("Where each result comes from")
    ui.table([{"Result": a, "Script": b, "Saved files": c} for a, b, c in SOURCES])
    st.caption("Every number on the result tabs is read from these files. The full map is docs/traceability.md. "
               "Live runs are demonstrations and are not saved anywhere.")
