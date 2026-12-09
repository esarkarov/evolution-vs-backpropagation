import streamlit as st

from app.core import data
from app.core import plots
from app import ui

TIMEOUT = 180
PANEL = "c"


def job(seed):
    return dict(kind="bp", activation="tanh", hidden=2, seed=seed)


def presets():
    stuck = int(ui.kv("results/part_c/part_c_stuck_summary.csv")["seed"])
    solved = int(ui.csv("results/part_c/part_c_stuck_lines.csv")[0]["solved_seed"])
    return solved, stuck


def main_table():
    return [{"Method": r["label"], "Reached target": f"{r['successes']}/{r['units']}",
             "Success rate (95% interval)": f"{data.number(r['success_rate'], 2)} ({data.interval(r['rate_low'], r['rate_high'], 2)})",
             "Expected running time": data.number(r["ert"], 0)} for r in ui.csv("results/part_c/part_c_summary.csv")]


def stuck_metrics():
    kv = ui.kv("results/part_c/part_c_stuck_summary.csv")
    seed = int(kv["seed"])
    saved = data.find(ui.csv("results/part_c/part_c.csv"), stage="main", config="bp", seed=seed, status="ok")
    saturation = " / ".join(f"{float(kv[f'hidden_{i}_share_saturated']) * 100:.1f}%" for i in (1, 2))
    return seed, [("Validation accuracy", data.number(saved["best_valid_acc"])),
                  ("Gradient norm", data.number(kv["gradient_norm"])),
                  ("Saturated hidden units", saturation),
                  ("Negative Hessian eigenvalues", kv["hessian_negative"])]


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
    lines = ui.csv("results/part_c/part_c_stuck_lines.csv")
    blocked = sum(1 for line in lines if line["no_barrier"] == "False")
    return f"A loss barrier lies on {blocked} of {len(lines)} straight lines from the stuck network to solved networks."


def stuck_curve_png():
    stuck_seed = int(ui.kv("results/part_c/part_c_stuck_summary.csv")["seed"])
    solved_seed = int(ui.csv("results/part_c/part_c_stuck_lines.csv")[0]["solved_seed"])
    return ((f"Stuck run (seed {stuck_seed})", ui.history(f"results/part_c/runs/bp_seed{stuck_seed}.npz")),
            (f"Solved run (seed {solved_seed})", ui.history(f"results/part_c/runs/bp_seed{solved_seed}.npz")))


def live_result(solved, stuck):
    state = ui.shown(PANEL)
    if not state:
        return
    seed, (result,) = state
    if not result["ok"]:
        ui.failure(result)
        return
    cells = st.columns(4)
    cells[0].metric("Validation accuracy", data.number(result["best_valid_accuracy"]))
    cells[1].metric("Cost", f"{result['cost']:,}")
    cells[2].metric("Outcome", "reached target" if result["success"] else "stuck")
    cells[3].metric("Wall time", f"{result['seconds']:.1f} s")
    if result["success"]:
        st.success(f"Seed {seed} reached the target at cost {result['cost']:,}.")
    else:
        st.error(f"Seed {seed} is stuck: it stopped by {result['stop_reason']} at validation accuracy "
                 f"{data.number(result['best_valid_accuracy'])}.")
    curve, boundary = st.columns([7, 5])
    with curve:
        ui.show_figure(plots.accuracy_curves({"Backpropagation": result}))
    points = ui.guard(ui.split)
    if points:
        with boundary:
            ui.show_figure(plots.boundary(result, points, "Kept network"), ui.SMALL_WIDTH)


def controls(solved, stuck):
    cells = st.columns([2, 2, 2, 1, 3])
    if cells[0].button(f"Run solved seed ({solved})", key="c_solved", disabled=ui.busy()):
        ui.request(PANEL, solved, [job(solved)], TIMEOUT)
    if cells[1].button(f"Run stuck seed ({stuck})", key="c_stuck", disabled=ui.busy()):
        ui.request(PANEL, stuck, [job(stuck)], TIMEOUT)
    seed = cells[3].number_input("Seed", 0, 29, solved, key="c_seed", label_visibility="collapsed")
    if cells[2].button("Run this seed", key="c_run", disabled=ui.busy()):
        ui.request(PANEL, int(seed), [job(int(seed))], TIMEOUT)
    cells[4].caption("Wait: about 1 s for a solved seed, about 15 s for a stuck one.")


def show():
    st.caption("A harder network with only two hidden units. Backpropagation often gets stuck; "
               "we compare it with a bigger EA population and with restarts.")
    pair = ui.guard(presets)
    if pair:
        controls(*pair)
        live_result(*pair)
    stuck = ui.guard(stuck_metrics)
    if stuck:
        st.markdown(f"##### The saved stuck run (seed {stuck[0]})")
        for cell, (label, value) in zip(st.columns(4), stuck[1]):
            cell.metric(label, value)
    st.markdown("##### Main results")
    rows = ui.guard(main_table)
    if rows:
        ui.table(rows)
    runs, groups, summary = (ui.guard(ui.csv, f"results/part_c/{name}.csv") for name in
                             ("part_c", "part_c_groups", "part_c_summary"))
    left, right = st.columns(2)
    with left:
        if runs and groups and summary:
            ui.show_static("ecdf_part_c", runs, groups, summary, width=ui.HALF_WIDTH)
            st.caption("Share of runs (or restart groups) at the target, by cost.")
            ui.larger_view("figures/part_c/part_c_ecdf.png")
    with right:
        pair_runs = ui.guard(stuck_curve_png)
        if pair_runs:
            ui.show_static("stuck_curve", *pair_runs, width=ui.HALF_WIDTH)
            st.caption("The stuck run stays below the target; the solved run reaches it.")
            ui.larger_view("figures/part_c/part_c_stuck_curve.png")
    with st.expander("Hypotheses"):
        rows = ui.guard(hypotheses)
        if rows:
            ui.table(rows)
    with st.expander("Details"):
        text = ui.guard(barrier_text)
        if text:
            st.write(text)
        st.caption("A barrier on a straight line does not prove that no downhill path exists. "
                   "Sources: results/part_c/part_c_summary.csv, part_c_stuck_summary.csv, part_c_stuck_lines.csv, "
                   "part_c_report.txt, part_c_stuck_report.txt.")
        ui.saved_image("figures/part_c/part_c_stuck_boundary.png", ui.HALF_WIDTH)
        ui.saved_image("figures/part_c/part_c_stuck_line.png", ui.HALF_WIDTH)
