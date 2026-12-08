import streamlit as st

import data
import plots
import ui

TIMEOUT = 60
NAMES = {"bp": "Backpropagation", "ea": "EA"}


def job(kind, seed):
    return dict(kind=kind, activation="tanh", hidden=4, seed=seed)


def saved_cost(kind, seed):
    rows = data.read_csv("results/part_b/part_b.csv")
    return data.find(rows, method=kind, seed=seed, status="ok")["cost_spent"]


def describe(kind, result, seed):
    st.metric("Final cost (units)", f"{result['cost']:,}")
    st.write(f"Success (validation accuracy >= 0.99): **{'yes' if result['success'] else 'no'}**; "
             f"stopped by {result['stop_reason']}.")
    st.write(f"Train accuracy {data.number(result['train_accuracy'])}, validation accuracy "
             f"{data.number(result['valid_accuracy'])}.")
    st.write(f"Wall time {result['seconds'] * 1000:,.0f} ms (rough: one run on this computer).")
    saved = ui.guard(saved_cost, kind, seed)
    if saved is not None:
        verdict = "identical" if int(saved) == result["cost"] else "different"
        st.caption(f"Saved Part B run for seed {seed}: cost {int(saved):,} ({verdict} to this live run).")


def show():
    st.header("Live comparison on 2-4-2")
    st.caption("Tuned defaults (B06 for backpropagation, E04 for the EA). Train and validation data only. "
               "Live runs are demonstrations, not official results, and nothing is saved.")
    seed = st.slider("Seed", 0, 29, 0, key="live_seed")
    left, right = st.columns(2)
    if left.button("Run backpropagation", key="live_bp"):
        ui.cached_run(job("bp", seed), TIMEOUT)
    if right.button("Run EA", key="live_ea"):
        ui.cached_run(job("ea", seed), TIMEOUT)
    results = {NAMES[kind]: ui.cached_result(job(kind, seed)) for kind in NAMES}
    for name, result in results.items():
        if result and not result["ok"]:
            st.error(f"{name}: {result['error']}")
    done = {name: r for name, r in results.items() if r and r["ok"]}
    if not done:
        st.info("Press a Run button.")
        return
    st.pyplot(plots.accuracy_curves(done))
    split = ui.guard(data.points)
    columns = st.columns(len(done))
    for column, (name, result) in zip(columns, done.items()):
        kind = "bp" if name == "Backpropagation" else "ea"
        with column:
            st.subheader(name)
            if split:
                st.pyplot(plots.boundary(result, split, f"{name}, kept network"))
            describe(kind, result, seed)
    if len(done) == 2:
        bp, ea = done["Backpropagation"], done["EA"]
        st.success(f"On this seed the EA needed {ea['cost'] / bp['cost']:,.0f} times the cost of backpropagation "
                   f"({ea['cost']:,} against {bp['cost']:,} units).")
        summary = ui.guard(data.read_csv, "results/part_b/part_b_comparison.csv")
        if summary:
            st.caption(f"Over 30 saved seeds the EA/backpropagation ERT ratio is "
                       f"{data.number(summary[0]['ert_ratio_ea_over_bp'], 1)} "
                       "(results/part_b/part_b_comparison.csv).")
