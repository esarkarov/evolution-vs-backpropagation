import streamlit as st

from app.core import data
from app import ui

SOURCES = [
    ("Tuning", "python -m experiments.tuning.run", "results/tuning/tuning_summary.csv"),
    ("Part B", "python -m experiments.part_b.stats", "results/part_b/part_b_summary.csv, part_b_comparison.csv"),
    ("Part B test accuracy", "python -m experiments.part_b.test_eval", "results/part_b/part_b_test_summary.csv"),
    ("Part C", "python -m experiments.part_c.stats", "results/part_c/part_c_summary.csv, part_c_comparison.csv"),
    ("Part C stuck run", "python -m experiments.part_c.stuck_run", "results/part_c/part_c_stuck_summary.csv"),
    ("Part D", "python -m experiments.part_d.stats", "results/part_d/part_d_summary.csv, part_d_movement_summary.csv"),
    ("Part D test accuracy", "python -m experiments.part_d.test_eval", "results/part_d/part_d_test_summary.csv"),
]


def headline():
    ratio = ui.csv("results/part_b/part_b_comparison.csv")[0]["ert_ratio_ea_over_bp"]
    part_c = {r["entry"]: r for r in ui.csv("results/part_c/part_c_summary.csv")}
    part_d = {r["entry"]: r for r in ui.csv("results/part_d/part_d_summary.csv")}
    single, big = part_c["bp"], part_c["ea1000"]
    step_ea, step_bp = part_d["ea_step"], part_d["bp_step"]
    return [("Part B: EA cost over backprop cost", f"{float(ratio):,.0f}x",
             "Both reach the target in every run; the EA needs far more cost."),
            ("Part C: backprop vs EA, population 1000",
             f"{single['successes']}/{single['units']} vs {big['successes']}/{big['units']}",
             "Success on the harder 2-2-2 network."),
            ("Part D: EA with step neurons",
             f"{step_ea['successes']}/{step_ea['runs']}",
             f"Backprop with step neurons: {step_bp['successes']}/{step_bp['runs']}.")]


def winners():
    rows = ui.csv("results/tuning/tuning_summary.csv")
    out = []
    for method, name in (("bp", "Backpropagation"), ("ea", "EA")):
        row = data.find(rows, method=method, phase="final", winner=1)
        out.append({"Method": name, "Tuned setting": row["config_id"], "Successes": f"{row['successes']}/{row['runs']}",
                    "ERT (cost units)": data.number(row["ert"], 1)})
    return out


def show():
    with st.container(border=True):
        st.markdown("**Start here.** Can an evolutionary algorithm train a small neural network as well as "
                    "backpropagation? We train the same tiny network on a two-moons problem both ways and compare "
                    "how much computing each one needs and how often it succeeds.")
    metrics = ui.guard(headline)
    if metrics:
        for column, (label, value, help_text) in zip(st.columns(3), metrics):
            column.metric(label, value)
            column.caption(help_text)
    st.subheader("The two methods")
    parsed = ui.guard(ui.methods)
    if parsed:
        header, body, _ = parsed
        ui.table([{(header[i] or "Aspect"): cell for i, cell in enumerate(row)} for row in body])
    with st.expander("Details"):
        if parsed:
            for note in parsed[2]:
                st.markdown(note)
        tuned = ui.guard(winners)
        if tuned:
            st.markdown("Tuned settings used in the live runs:")
            ui.table(tuned)
        st.markdown("Where each result comes from (see docs/reference/traceability.md for the full map):")
        ui.table([{"Result": a, "Script": b, "Saved files": c} for a, b, c in SOURCES])
        st.caption("Live runs are demonstrations and are not saved anywhere.")
