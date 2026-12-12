import streamlit as st

from app import ui
from app.core import data, plots

TIMEOUT = 180
PANEL = "c"


def job(seed):
    return dict(kind="bp", activation="tanh", hidden=2, seed=seed)


def summary():
    return {r["entry"]: r for r in ui.csv("results/part_c/part_c_summary.csv")}


def presets():
    stuck = int(ui.kv("results/part_c/part_c_stuck_summary.csv")["seed"])
    solved = int(ui.csv("results/part_c/part_c_stuck_lines.csv")[0]["solved_seed"])
    return solved, stuck, data.seed_limits(summary()["bp"]["seeds"])


def metrics():
    rows = summary()
    return [(name, data.success(rows[entry]["successes"], rows[entry]["units"])) for name, entry in
            (("Success, single backpropagation run", "bp"), ("Success, large EA population", "ea1000"),
             ("Success, backpropagation with restarts", "restart_first"))]


def main_table():
    return [{"Method": r["label"],
             "Success": data.success(r["successes"], r["units"], r["rate_low"], r["rate_high"]),
             "Expected running time": data.cost(r["ert"])} for r in summary().values()]


def stuck_text():
    kv = ui.kv("results/part_c/part_c_stuck_summary.csv")
    saved = data.find(ui.csv("results/part_c/part_c.csv"), stage="main", config="bp", seed=kv["seed"], status="ok")
    first, second = (f"{float(kv[f'hidden_{i}_share_saturated']) * 100:.1f}%" for i in (1, 2))
    return (f"Seed {kv['seed']} stopped at validation accuracy {data.number(saved['best_valid_acc'])}. Its two hidden "
            f"units are saturated (nearly flat) on {first} and {second} of the training points, so little gradient "
            f"gets through: the gradient norm is only {data.number(kv['gradient_norm'])}.")


def stuck_runs():
    solved, stuck, _ = presets()
    return ((f"stuck run (seed {stuck})", ui.history(f"results/part_c/runs/bp_seed{stuck}.npz")),
            (f"solved run (seed {solved})", ui.history(f"results/part_c/runs/bp_seed{solved}.npz")), ui.target())


def hypotheses():
    rows = []
    for line in ui.lines("results/part_c/part_c_report.txt"):
        stripped = line.strip()
        if stripped[:1] == "H" and stripped[1:2].isdigit() and ": " in stripped:
            text, verdict = stripped.rsplit(": ", 1)
            rows.append({"Hypothesis": text, "Verdict": verdict})
    for line in ui.lines("results/part_c/part_c_stuck_report.txt"):
        if line.startswith("H6"):
            rows.append({"Hypothesis": "H6 (exploratory): the stuck run's hidden boundaries are nearly parallel and "
                                       "every tested line has a loss barrier",
                         "Verdict": "not held" if line.rstrip().endswith("not held.") else "held"})
    return rows


def barrier_text():
    kv = ui.kv("results/part_c/part_c_stuck_summary.csv")
    lines = ui.csv("results/part_c/part_c_stuck_lines.csv")
    blocked = sum(1 for line in lines if line["no_barrier"] == "False")
    return (f"A loss barrier lies on {blocked} of {len(lines)} straight lines from the stuck network to solved "
            f"networks. This does not prove that no downhill path exists. The Hessian of the loss at the stuck "
            f"network has {kv['hessian_negative']} negative eigenvalues, so the loss still curves downwards in some "
            f"directions.")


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
        st.error(f"Seed {seed} is stuck: it stopped by {result['stop_reason']} below the target.")
    ui.live_figures(result, "Backpropagation")


def live_panel(solved, stuck, limits):
    st.subheader("Try it: backpropagation on one seed")
    seed = ui.example_seed(PANEL, {f"Solved example (seed {solved})": solved, f"Stuck example (seed {stuck})": stuck},
                           limits)
    if ui.run_button("Run", PANEL):
        ui.request(PANEL, seed, [job(seed)], TIMEOUT)
    st.caption("A stuck run takes much longer than a solved one, because it continues until its patience runs out.")
    live_result()


def details():
    rows = ui.guard(hypotheses)
    if rows:
        st.markdown("**Hypotheses**")
        ui.table(rows)
    text = ui.guard(barrier_text)
    if text:
        st.markdown("**Is the stuck run in a local minimum?**")
        st.markdown(text)
    runs, groups, rows = (ui.guard(ui.csv, f"results/part_c/{name}.csv") for name in
                          ("part_c", "part_c_groups", "part_c_summary"))
    if runs and groups and rows:
        st.markdown("**Cost of every method**")
        ui.show_static("ecdf_part_c", runs, groups, rows)
        st.caption("Share of runs (or restart groups) that had reached the target by that cost.")


def show():
    ui.statement("With only two hidden units, backpropagation often gets stuck. Restarts or a large EA population help.")
    numbers = ui.guard(metrics)
    if numbers:
        ui.headline(numbers)
    rows = ui.guard(main_table)
    if rows:
        ui.table(rows)
    text = ui.guard(stuck_text)
    if text:
        st.subheader("What a stuck run looks like")
        st.markdown(text)
    pair = ui.guard(stuck_runs)
    if pair:
        ui.show_static("stuck_curve", *pair)
    seeds = ui.guard(presets)
    if seeds:
        live_panel(*seeds)
    with ui.more_details():
        details()
