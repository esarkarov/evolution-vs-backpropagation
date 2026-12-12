import streamlit as st

from app import ui
from app.core import data, plots

TIMEOUT = 60
PANEL = "live"
NAMES = {"bp": "Backpropagation", "ea": "EA"}


def job(kind, seed):
    return dict(kind=kind, activation="tanh", hidden=4, seed=seed)


def limits():
    return data.seed_limits(ui.csv("results/part_b/part_b_summary.csv")[0]["seeds"])


def saved_run(kind, seed):
    row = data.find(ui.csv("results/part_b/part_b.csv"), method=kind, seed=seed, status="ok")
    return dict(cost=int(row["cost_spent"]), success=row["success"] == "1",
                history=ui.history(f"results/part_b/runs/{kind}_seed{seed}.npz"))


def saved_pair(seed):
    return {kind: saved_run(kind, seed) for kind in NAMES}


def sentence(pair):
    bp, ea = pair["bp"], pair["ea"]
    if bp["success"] and ea["success"]:
        return (f"Backpropagation reached the target at cost {bp['cost']:,}; the EA needed {ea['cost']:,}, "
                f"{data.amount(ea['cost'] / bp['cost'])} times as much.")
    return " ".join(f"{NAMES[kind]} {'reached the target' if result['success'] else 'stopped without reaching the target'} "
                    f"at cost {result['cost']:,}." for kind, result in pair.items())


def headline(pair):
    bp, ea = pair["bp"], pair["ea"]
    both = bp["success"] and ea["success"]
    ui.headline([("Backpropagation cost", f"{bp['cost']:,}"), ("EA cost", f"{ea['cost']:,}"),
                 ("EA cost over backpropagation cost", f"{data.amount(ea['cost'] / bp['cost'])}x" if both else "not defined")])


def curves(pair):
    ui.show_figure(plots.accuracy_curves({NAMES[kind]: result for kind, result in pair.items()}, ui.target()))


def details(pair, seed):
    ui.table([{"Method": NAMES[kind], "Cost": f"{result['cost']:,}",
               "Validation accuracy": data.number(result["best_valid_accuracy"]),
               "Success": "yes" if result["success"] else "no",
               "Wall time": f"{data.amount(result['seconds'] * 1000)} ms"} for kind, result in pair.items()])
    saved = ui.guard(saved_pair, seed)
    if saved:
        same = all(saved[kind]["cost"] == pair[kind]["cost"] for kind in pair)
        st.markdown(f"The costs are {'identical to' if same else 'different from'} the saved Part B runs for seed {seed}.")
    st.caption("Wall time is approximate: one run on this computer.")


def saved_view(seed):
    saved = ui.guard(saved_pair, seed)
    if saved:
        headline(saved)
        st.info(f"These are the saved runs for seed {seed}. Press Run both methods to repeat them live.")
        curves(saved)


def live_view(seed, results):
    failed = [result for result in results if not result["ok"]]
    if failed:
        ui.failure(failed[0])
        return
    pair = dict(zip(NAMES, results))
    headline(pair)
    st.success(f"Live run, seed {seed}. {sentence(pair)}")
    with st.container(horizontal=True):
        curves(pair)
        points = ui.guard(ui.split)
        if points:
            ui.show_figure(plots.boundary({NAMES[kind]: result for kind, result in pair.items()}, points))
    with ui.more_details():
        details(pair, seed)


def show():
    ui.statement("Same network, same seed, two methods: how much does each one spend to reach the target?")
    allowed = ui.guard(limits)
    if not allowed:
        return
    with st.container(horizontal=True, vertical_alignment="bottom"):
        seed = int(st.number_input("Seed", *allowed, key="live_seed", width=160, disabled=ui.busy()))
        pressed = ui.run_button("Run both methods", PANEL)
    if pressed:
        ui.request(PANEL, seed, [job(kind, seed) for kind in NAMES], TIMEOUT)
    state = ui.shown(PANEL)
    if state:
        live_view(*state)
    else:
        saved_view(seed)
