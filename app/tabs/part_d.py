import streamlit as st

from app.core import data
from app.core import plots
from app import ui

TIMEOUT = 120
PANEL = "d"
SUCCEEDING, FAILING = 0, 1


def job(seed):
    return dict(kind="ea", activation="step", hidden=4, seed=seed)


def main_table():
    tests = {r["config"]: r for r in ui.csv("results/part_d/part_d_test_summary.csv")}
    rows = []
    for r in ui.csv("results/part_d/part_d_summary.csv"):
        test = tests.get(r["entry"])
        rows.append({"Method": r["label"], "Reached target": f"{r['successes']}/{r['runs']}",
                     "Success rate (95% interval)": f"{data.number(r['success_rate'], 2)} ({data.interval(r['rate_ci_low'], r['rate_ci_high'], 2)})",
                     "Expected running time": data.number(r["ert"], 0) if r["ert"] else "not defined",
                     "Validation accuracy, median": data.number(r["median_valid_acc"]),
                     "Test accuracy, median": data.number(test["median_test_accuracy"]) if test else "quoted from Part B"})
    return rows


def movement_png():
    labels = {r["entry"]: r["label"] for r in ui.csv("results/part_d/part_d_summary.csv")}
    return ui.csv("results/part_d/part_d_movement_summary.csv"), labels


def check_lines():
    keep = ("Output layer", "  seed", "  step")
    return "\n".join(line for line in ui.lines("results/part_d/part_d_checks.txt") if line.startswith(keep))


def live_panel():
    st.markdown("##### Live: the step EA on one seed")
    cells = st.columns(3)
    if cells[0].button(f"Succeeding seed ({SUCCEEDING})", key="d_ok", disabled=ui.busy()):
        ui.request(PANEL, SUCCEEDING, [job(SUCCEEDING)], TIMEOUT)
    if cells[1].button(f"Failing seed ({FAILING})", key="d_fail", disabled=ui.busy()):
        ui.request(PANEL, FAILING, [job(FAILING)], TIMEOUT)
    seed = cells[2].number_input("Seed", 0, 19, SUCCEEDING, key="d_seed", label_visibility="collapsed")
    if st.button("Run this seed", key="d_run", disabled=ui.busy()):
        ui.request(PANEL, int(seed), [job(int(seed))], TIMEOUT)
    st.caption("Wait: about 1 s for a succeeding seed, about 5 s for a failing one.")
    state = ui.shown(PANEL)
    if not state:
        return
    shown_seed, (result,) = state
    if not result["ok"]:
        ui.failure(result)
        return
    metrics = st.columns(4)
    metrics[0].metric("Cost", f"{result['cost']:,}")
    metrics[1].metric("Validation accuracy", data.number(result["best_valid_accuracy"]))
    metrics[2].metric("Reached target", "yes" if result["success"] else "no")
    metrics[3].metric("Wall time", f"{result['seconds']:.1f} s")
    ui.show_figure(plots.accuracy_curves({"EA": result}), 520)
    with st.expander("Decision boundary"):
        points = ui.guard(ui.split)
        if points:
            ui.show_figure(plots.boundary(result, points, "Kept step network"), ui.SMALL_WIDTH)


def show():
    st.caption("The hidden neurons are replaced by steps (output -1 or 1), so they have no useful slope.")
    st.markdown("A step is flat everywhere except at its jump, so its slope is 0 wherever the data lies. "
                "Backpropagation multiplies the hidden-layer gradient by that slope, so the input-to-hidden weights "
                "receive exactly zero and never move; only the output weights learn. The EA does not use slopes, "
                "so it can change every weight.")
    rows = ui.guard(main_table)
    if rows:
        ui.table(rows)
    chart, live = st.columns([7, 5])
    with chart:
        loaded = ui.guard(movement_png)
        if loaded:
            ui.show_static("movement", *loaded)
            st.caption("How far each group of weights moves from its start. A 0 means the weights never changed.")
            ui.larger_view("figures/part_d/part_d_movement.png")
    with live:
        live_panel()
    with st.expander("Details"):
        text = ui.guard(check_lines)
        if text:
            st.markdown("Finite-difference check of the gradients on the step network:")
            st.code(text)
            st.caption("A difference of 0 in the hidden layer matches the zero gradient only because the loss is "
                       "piecewise constant; the output-layer check is the meaningful one. "
                       "Sources: results/part_d/part_d_summary.csv, part_d_movement_summary.csv, "
                       "part_d_test_summary.csv, part_d_checks.txt.")
