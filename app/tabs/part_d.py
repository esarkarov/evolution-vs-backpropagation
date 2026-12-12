import streamlit as st

from app import ui
from app.core import data, plots

TIMEOUT = 120
PANEL = "d"
MAIN = {"bp_step": "Backpropagation, step neurons", "ea_step": "EA, step neurons"}
CONTROLS = {"bp_frozen": "Backpropagation, tanh, hidden layer frozen (control)",
            "bp_ste": "Backpropagation, step neurons, straight-through gradient (bonus)"}
REFERENCES = {"tanh_bp": "Backpropagation, tanh (Part B reference)", "tanh_ea": "EA, tanh (Part B reference)"}


def job(seed):
    return dict(kind="ea", activation="step", hidden=4, seed=seed)


def summary():
    return {r["entry"]: r for r in ui.csv("results/part_d/part_d_summary.csv")}


def metrics():
    share = {entry: data.success(r["successes"], r["runs"]) for entry, r in summary().items()}
    bp, ea = share["tanh_bp"], share["tanh_ea"]
    return [("Success, backpropagation, step neurons", share["bp_step"]),
            ("Success, EA, step neurons", share["ea_step"]),
            ("For comparison: tanh network (backpropagation and EA)", bp if bp == ea else f"{bp} and {ea}")]


def results_table(names):
    rows = summary()
    return [{"Method": name,
             "Success": data.success(rows[entry]["successes"], rows[entry]["runs"], rows[entry]["rate_ci_low"],
                                     rows[entry]["rate_ci_high"]),
             "Expected running time": data.cost(rows[entry]["ert"]),
             "Median validation accuracy": data.number(rows[entry]["median_valid_acc"])}
            for entry, name in names.items()]


def movement_rows():
    return ui.csv("results/part_d/part_d_movement_summary.csv")


def control_movement():
    table = []
    for group, label in plots.WEIGHT_GROUPS.items():
        row = {"Weight group": label}
        for config, name in CONTROLS.items():
            found = data.find(movement_rows(), config=config, group=group)
            unchanged = found["seeds_exactly_unchanged"] == found["runs"]
            row[name] = "0, never changes" if unchanged else data.amount(found["median_l2"])
        table.append(row)
    return table


def test_sentence():
    tests = {r["config"]: data.number(r["median_test_accuracy"])
             for r in ui.csv("results/part_d/part_d_test_summary.csv")}
    return (f"Median test accuracy with step neurons: {tests['bp_step']} for backpropagation and {tests['ea_step']} "
            "for the EA.")


def check_text():
    value = data.output_layer_check(ui.lines("results/part_d/part_d_checks.txt"))
    return (f"In the output layer, the finite-difference check agrees with the gradients to {value}. In the hidden "
            "layer the check cannot validate anything, because the loss is piecewise constant there (full output: "
            "results/part_d/part_d_checks.txt).")


def presets():
    rows = [r for r in ui.csv("results/part_d/part_d.csv")
            if r["stage"] == "main" and r["config"] == "ea_step" and r["status"] == "ok"]
    good, bad = (min(int(r["seed"]) for r in rows if r["success"] == flag) for flag in ("1", "0"))
    return good, bad, data.seed_limits(summary()["ea_step"]["seeds"])


def live_result():
    state = ui.shown(PANEL)
    if not state:
        return
    seed, (result,) = state
    if not result["ok"]:
        ui.failure(result)
        return
    if result["success"]:
        st.success(f"Seed {seed} reached the target.")
    else:
        st.error(f"Seed {seed} failed: it stopped by {result['stop_reason']} below the target.")
    ui.live_figures(result, "EA")


def live_panel(good, bad, limits):
    st.subheader("Try it: the EA with step neurons on one seed")
    seed = ui.example_seed(PANEL, {f"Succeeding example (seed {good})": good, f"Failing example (seed {bad})": bad},
                           limits)
    if ui.run_button("Run", PANEL):
        ui.request(PANEL, seed, [job(seed)], TIMEOUT)
    live_result()


def details():
    rows = ui.guard(results_table, CONTROLS | REFERENCES)
    if rows:
        st.markdown("**Controls and bonus**")
        ui.table(rows)
    rows = ui.guard(control_movement)
    if rows:
        st.markdown("Median distance each weight group moves from its start:")
        ui.table(rows)
    text = ui.guard(test_sentence)
    if text:
        st.markdown("**Test accuracy**")
        st.markdown(text)
    text = ui.guard(check_text)
    if text:
        st.markdown("**Gradient check**")
        st.markdown(text)


def show():
    ui.statement("With step neurons, backpropagation cannot train the hidden layer, but the EA can.")
    st.markdown("A step neuron jumps between two values and is flat everywhere else, so its slope is 0. "
                "Backpropagation multiplies by that slope, so the input-to-hidden weights never change. "
                "The EA does not use slopes.")
    numbers = ui.guard(metrics)
    if numbers:
        ui.headline(numbers)
    rows = ui.guard(results_table, MAIN)
    if rows:
        ui.table(rows)
    rows = ui.guard(movement_rows)
    if rows:
        st.subheader("Which weights can each method change?")
        ui.show_static("movement", rows)
        st.caption("For the EA, the distance is measured to the closest member of its first population.")
    seeds = ui.guard(presets)
    if seeds:
        live_panel(*seeds)
    with ui.more_details():
        details()
