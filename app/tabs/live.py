import streamlit as st

from app.core import data
from app.core import plots
from app import ui

TIMEOUT = 60
PANEL = "live"


def job(kind, seed):
    return dict(kind=kind, activation="tanh", hidden=4, seed=seed)


def saved_cost(kind, seed):
    rows = ui.csv("results/part_b/part_b.csv")
    return data.find(rows, method=kind, seed=seed, status="ok")["cost_spent"]


def sentence(bp, ea):
    if bp["success"] and ea["success"]:
        return (f"Backprop reached the target at cost {bp['cost']:,}; the EA needed {ea['cost']:,}, "
                f"{ea['cost'] / bp['cost']:,.0f} times more.")
    parts = []
    for name, result in (("Backprop", bp), ("The EA", ea)):
        parts.append(f"{name} reached the target at cost {result['cost']:,}" if result["success"]
                     else f"{name} stopped at cost {result['cost']:,} without reaching the target")
    return "; ".join(parts) + "."


def metrics(column, name, result):
    column.markdown(f"**{name}**")
    cells = column.columns(4)
    cells[0].metric("Cost", f"{result['cost']:,}")
    cells[1].metric("Validation accuracy", data.number(result["valid_accuracy"]))
    cells[2].metric("Reached target", "yes" if result["success"] else "no")
    cells[3].metric("Wall time", f"{result['seconds'] * 1000:,.0f} ms")


def show():
    controls, results = st.columns([1, 4])
    with controls:
        st.markdown("**Same network, two methods**")
        seed = st.number_input("Seed", 0, 29, 0, key="live_seed")
        if ui.run_button("Run both methods", "live_run"):
            ui.request(PANEL, int(seed), [job("bp", int(seed)), job("ea", int(seed))], TIMEOUT)
        st.caption("Takes about a second.")
    with results:
        state = ui.shown(PANEL)
        if not state:
            st.info("Choose a seed and press Run both methods.")
            return
        shown_seed, (bp, ea) = state
        if not (bp["ok"] and ea["ok"]):
            ui.failure(bp if not bp["ok"] else ea)
            return
        st.markdown(f"##### Seed {shown_seed}")
        left, right = st.columns(2)
        metrics(left, "Backpropagation", bp)
        metrics(right, "EA", ea)
        st.success(sentence(bp, ea))
        chart, boundaries = st.columns([7, 7])
        with chart:
            ui.show_figure(plots.accuracy_curves({"Backpropagation": bp, "EA": ea}))
        points = ui.guard(ui.split)
        if points:
            with boundaries:
                first, second = st.columns(2)
                with first:
                    ui.show_figure(plots.boundary(bp, points, "Backpropagation"), ui.SMALL_WIDTH)
                with second:
                    ui.show_figure(plots.boundary(ea, points, "EA"), ui.SMALL_WIDTH)
        with st.expander("Details"):
            for kind, name, result in (("bp", "Backpropagation", bp), ("ea", "EA", ea)):
                saved = ui.guard(saved_cost, kind, shown_seed)
                if saved is not None:
                    same = "identical" if int(saved) == result["cost"] else "different"
                    st.write(f"{name}: the saved Part B run for seed {shown_seed} cost {int(saved):,} ({same} to this live run).")
            st.caption("Live runs use the tuned settings, train and validation data only, and are not saved. "
                       "Wall time is rough: one run on this computer.")
