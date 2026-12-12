import streamlit as st

from app import ui
from app.core import data

SOURCES = [
    ("Overview: tuned settings", "experiments.tuning.run", "results/tuning/tuning_summary.csv"),
    ("Part B and Live comparison: saved runs", "experiments.part_b.run", "results/part_b/part_b.csv, runs/"),
    ("Part B: success, cost, ratio", "experiments.part_b.stats",
     "results/part_b/part_b_summary.csv, part_b_comparison.csv"),
    ("Part B: test accuracy", "experiments.part_b.test_eval", "results/part_b/part_b_test_summary.csv"),
    ("Part B: wall time", "experiments.part_b.timing", "results/part_b/part_b_timing_summary.csv"),
    ("Part B: decision boundaries", "experiments.part_b.figures", "figures/part_b/part_b_boundaries.png"),
    ("Part C: saved runs", "experiments.part_c.run", "results/part_c/part_c.csv, runs/"),
    ("Part C: success, cost, hypotheses", "experiments.part_c.stats",
     "results/part_c/part_c_summary.csv, part_c_groups.csv, part_c_report.txt"),
    ("Part C: stuck run", "experiments.part_c.stuck_run",
     "results/part_c/part_c_stuck_summary.csv, part_c_stuck_lines.csv, part_c_stuck_report.txt"),
    ("Part D: example seeds", "experiments.part_d.run", "results/part_d/part_d.csv"),
    ("Part D: success, cost, accuracy", "experiments.part_d.stats", "results/part_d/part_d_summary.csv"),
    ("Part D: weight movement", "experiments.part_d.movement", "results/part_d/part_d_movement_summary.csv"),
    ("Part D: gradient check", "experiments.part_d.checks", "results/part_d/part_d_checks.txt"),
    ("Part D: test accuracy", "experiments.part_d.test_eval", "results/part_d/part_d_test_summary.csv"),
]
PARAMETERS = {
    "bp": {"batch_size": "batch size", "lr": "learning rate", "momentum": "momentum"},
    "ea": {"pop_size": "population", "tournament_size": "tournament size", "crossover_rate": "crossover rate",
           "alpha": "BLX alpha", "sigma_init": "first mutation step", "sigma_min": "smallest mutation step",
           "n_elites": "elites", "init_scale": "initial weight spread"},
}


def headline():
    ratio = ui.csv("results/part_b/part_b_comparison.csv")[0]["ert_ratio_ea_over_bp"]
    part_c = {r["entry"]: r for r in ui.csv("results/part_c/part_c_summary.csv")}
    part_d = {r["entry"]: r for r in ui.csv("results/part_d/part_d_summary.csv")}
    single, big = part_c["bp"], part_c["ea1000"]
    step_bp, step_ea = part_d["bp_step"], part_d["ea_step"]
    return [("Part B: EA cost over backpropagation cost", f"{data.amount(ratio)}x",
             "Both methods reach the target in every run, but the EA spends far more."),
            ("Part C: success, backpropagation vs large EA",
             f"{data.success(single['successes'], single['units'])} vs {data.success(big['successes'], big['units'])}",
             "With only two hidden units, backpropagation often gets stuck."),
            ("Part D: success, backpropagation vs EA",
             f"{data.success(step_bp['successes'], step_bp['runs'])} vs {data.success(step_ea['successes'], step_ea['runs'])}",
             "With step neurons, only the EA can train the hidden layer.")]


def settings():
    rows = ui.csv("results/tuning/tuning_summary.csv")
    out = []
    for method, name in (("bp", "Backpropagation"), ("ea", "EA")):
        row = data.find(rows, method=method, phase="final", winner=1)
        out.append({"Method": name, "Chosen setting": row["config_id"],
                    "Parameters": ", ".join(f"{label} {row[key]}" for key, label in PARAMETERS[method].items())})
    return out


def show():
    ui.statement("Can an evolutionary algorithm (EA) train a small neural network as well as backpropagation?")
    st.markdown("We train the same small network on the two-moons problem both ways, and compare how often each "
                "method succeeds and how much computing it spends.")
    metrics = ui.guard(headline)
    if metrics:
        for column, (label, value, note) in zip(st.columns(3), metrics):
            column.metric(label, value)
            column.caption(note)
    parsed = ui.guard(ui.methods)
    if parsed:
        header, body, notes = parsed
        ui.table([{(header[i] or "Aspect"): cell for i, cell in enumerate(row)} for row in body])
        for note in notes:
            st.markdown(note)
    with ui.more_details():
        tuned = ui.guard(settings)
        if tuned:
            st.markdown("Settings chosen by tuning and used in every live run:")
            ui.table(tuned)
    with st.expander("Where do these numbers come from?"):
        st.markdown("Every result is read from a saved file. Run a script with `python -m` and its name. "
                    "The methods table is read from docs/reference/methods.md, and the full map is in "
                    "docs/reference/traceability.md. Live runs are demonstrations and are not saved.")
        ui.table([{"Shown in": a, "Script": b, "Saved files": c} for a, b, c in SOURCES])
