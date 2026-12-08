import streamlit as st

import data
import plots
import ui

TIMEOUT = 120
GROUPS = {"Wih": "Wih (input to hidden)", "bh": "bh (hidden bias)", "Who": "Who (hidden to output)",
          "bo": "bo (output bias)"}


def main_table():
    tests = {r["config"]: r for r in data.read_csv("results/part_d/part_d_test_summary.csv")}
    rows = []
    for r in data.read_csv("results/part_d/part_d_summary.csv"):
        test = tests.get(r["entry"])
        rows.append({"Method": r["label"], "Success": f"{r['successes']}/{r['runs']}",
                     "Success rate, exact 95%": f"{data.number(r['success_rate'], 2)} ({data.interval(r['rate_ci_low'], r['rate_ci_high'], 2)})",
                     "ERT (cost units)": data.number(r["ert"], 0) if r["ert"] else "not defined",
                     "Validation accuracy, median / min": f"{data.number(r['median_valid_acc'])} / {data.number(r['min_valid_acc'])}",
                     "Test accuracy, median / min": f"{data.number(test['median_test_accuracy'])} / {data.number(test['min_test_accuracy'])}" if test else "quoted from Part B (part_d_test_reference.txt)"})
    return rows


def movement_table():
    rows = data.read_csv("results/part_d/part_d_movement_summary.csv")
    configs = list(dict.fromkeys(r["config"] for r in rows))
    table = []
    for config in configs:
        entry = {"Configuration": config}
        for r in rows:
            if r["config"] == config:
                entry[GROUPS[r["group"]]] = f"{data.number(r['median_l2'], 2)} ({r['seeds_changed']}/{r['runs']} seeds changed)"
        table.append(entry)
    return table


def saved_run(seed):
    rows = data.read_csv("results/part_d/part_d.csv")
    return data.find(rows, stage="main", config="ea_step", seed=seed, status="ok")


def live_panel():
    st.subheader("Live: the step EA on one seed")
    st.caption("A demonstration, not an official run. A run that does not reach the target ends by patience "
               "and can take several seconds.")
    seed = st.slider("Seed", 0, 19, 0, key="d_seed")
    job = dict(kind="ea", activation="step", hidden=4, seed=seed)
    if st.button("Run the step EA", key="d_run"):
        ui.cached_run(job, TIMEOUT)
    result = ui.cached_result(job)
    if not result:
        return
    if not result["ok"]:
        st.error(result["error"])
        return
    left, right = st.columns(2)
    left.pyplot(plots.accuracy_curves({"EA": result}))
    split = ui.guard(data.points)
    if split:
        right.pyplot(plots.boundary(result, split, "Kept step network"))
    verdict = "Reached the target" if result["success"] else f"Did not reach the target (stopped by {result['stop_reason']})"
    st.write(f"{verdict}: best validation accuracy {data.number(result['best_valid_accuracy'])}, cost {result['cost']:,}, "
             f"wall time {result['seconds']:.1f} s.")
    saved = ui.guard(saved_run, seed)
    if saved:
        st.caption(f"Saved Part D run for seed {seed}: success {saved['success']}, cost {int(saved['cost_spent']):,} "
                   f"({'identical' if int(saved['cost_spent']) == result['cost'] else 'different'} cost).")


def show():
    st.header("Part D: step neurons in the hidden layer")
    st.caption("2-4-2 network with step(z) = 1 if z > 0 else -1 in the hidden layer, Part B settings, "
               "not retuned. Read from results/part_d/.")
    st.subheader("Main results")
    rows = ui.guard(main_table)
    if rows:
        ui.table(rows)
        st.caption("Test accuracy comes from results/part_d/part_d_test_summary.csv. Reference rows quote Part B "
                   "and were not rerun.")
    st.subheader("Why backpropagation cannot change the hidden layer")
    st.markdown("A step is flat everywhere except at the jump, so its derivative is 0 at every point the data "
                "reaches. The chain rule multiplies the hidden-layer gradient by that derivative, so `Wih` and `bh` "
                "receive an exactly zero gradient and never move. Only `Who` and `bo` learn. The EA does not use "
                "gradients, so it can change all weights.")
    st.subheader("Measured weight movement")
    rows = ui.guard(movement_table)
    if rows:
        ui.table(rows)
        st.caption("Median L2 distance from the start (EA: nearest initial member, a proxy). "
                   "Read from results/part_d/part_d_movement_summary.csv.")
    ui.image("figures/part_d/part_d_movement.png", "Weight movement by group and method.")
    live_panel()
