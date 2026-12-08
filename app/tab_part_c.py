import streamlit as st

import data
import plots
import ui

TIMEOUT = 180
FIGURES = (("figures/part_c/part_c_ecdf.png", "Cost to target, all methods."),
           ("figures/part_c/part_c_stuck_curve.png", "The stuck run: loss and validation accuracy against cost."),
           ("figures/part_c/part_c_stuck_boundary.png", "The stuck run: hidden boundaries and hidden space."),
           ("figures/part_c/part_c_stuck_line.png", "Loss along straight lines to solved networks."))


def main_table():
    rows = []
    for r in data.read_csv("results/part_c/part_c_summary.csv"):
        rows.append({"Method": r["label"], "Seeds": r["seeds"], "Success": f"{r['successes']}/{r['units']}",
                     "Success rate, exact 95%": f"{data.number(r['success_rate'], 2)} ({data.interval(r['rate_low'], r['rate_high'], 2)})",
                     "ERT (cost units)": data.number(r["ert"], 0),
                     "ERT bootstrap 95%": data.interval(r["ert_low"], r["ert_high"], 0)})
    return rows


def ratios():
    labels = {r["entry"]: r["label"] for r in data.read_csv("results/part_c/part_c_summary.csv")}
    return [{"Numerator": labels[r["numerator"]], "Denominator": labels[r["denominator"]],
             "ERT ratio": data.number(r["ert_ratio"], 2), "Bootstrap 95%": data.interval(r["ci_low"], r["ci_high"], 2)}
            for r in data.read_csv("results/part_c/part_c_comparison.csv")]


def stuck_numbers():
    kv = data.read_kv("results/part_c/part_c_stuck_summary.csv")
    lines = data.read_csv("results/part_c/part_c_stuck_lines.csv")
    blocked = sum(1 for line in lines if line["no_barrier"] == "False")
    return [{"Quantity": "Stuck run seed", "Value": kv["seed"]},
            {"Quantity": "Training loss", "Value": data.number(kv["loss"])},
            {"Quantity": "Gradient norm", "Value": data.number(kv["gradient_norm"])},
            {"Quantity": "Hidden unit 1, share of points saturated", "Value": data.number(kv["hidden_1_share_saturated"])},
            {"Quantity": "Hidden unit 2, share of points saturated", "Value": data.number(kv["hidden_2_share_saturated"])},
            {"Quantity": "Hessian: negative eigenvalues", "Value": kv["hessian_negative"]},
            {"Quantity": "Hessian: near zero / positive", "Value": f"{kv['hessian_near_zero']} / {kv['hessian_positive']}"},
            {"Quantity": "Angle between hidden boundaries (degrees)", "Value": data.number(kv["boundary_angle_degrees"], 1)},
            {"Quantity": "Straight lines to solved networks with a loss barrier", "Value": f"{blocked} of {len(lines)}"}]


def saved_run(seed):
    rows = data.read_csv("results/part_c/part_c.csv")
    return data.find(rows, stage="main", config="bp", seed=seed, status="ok")


def live_panel():
    st.subheader("Live: one backpropagation run on 2-2-2")
    st.caption("A demonstration, not an official run. A run that fails ends by patience with validation accuracy "
               "below the target; it can take about half a minute.")
    seed = st.slider("Seed", 0, 29, 0, key="c_seed")
    job = dict(kind="bp", activation="tanh", hidden=2, seed=seed)
    if st.button("Run backpropagation on 2-2-2", key="c_run"):
        ui.cached_run(job, TIMEOUT)
    result = ui.cached_result(job)
    if not result:
        return
    if not result["ok"]:
        st.error(result["error"])
        return
    left, right = st.columns(2)
    left.pyplot(plots.accuracy_curves({"Backpropagation": result}))
    split = ui.guard(data.points)
    if split:
        right.pyplot(plots.boundary(result, split, "Kept network, 2-2-2"))
    if result["success"]:
        st.success(f"Reached the target: validation accuracy {data.number(result['valid_accuracy'])} at cost {result['cost']:,}.")
    else:
        st.error(f"Stuck: stopped by {result['stop_reason']} at cost {result['cost']:,} with best validation accuracy "
                 f"{data.number(result['best_valid_accuracy'])}.")
    st.write(f"Wall time {result['seconds']:.1f} s.")
    saved = ui.guard(saved_run, seed)
    if saved:
        st.caption(f"Saved Part C run for seed {seed}: success {saved['success']}, cost {int(saved['cost_spent']):,}, "
                   f"best validation accuracy {data.number(saved['best_valid_acc'])}, stop {saved['stop_reason']} "
                   f"({'identical' if int(saved['cost_spent']) == result['cost'] else 'different'} cost).")


def show():
    st.header("Part C: the harder 2-2-2 network")
    st.caption("Part B settings, not retuned. Read from results/part_c/.")
    st.subheader("Main results")
    rows = ui.guard(main_table)
    if rows:
        ui.table(rows)
    st.subheader("ERT ratios, EA over restarts")
    rows = ui.guard(ratios)
    if rows:
        ui.table(rows)
    live_panel()
    st.subheader("The stuck run")
    rows = ui.guard(stuck_numbers)
    if rows:
        ui.table(rows)
    st.caption("A barrier on a straight line does not prove that no downhill path exists "
               "(results/part_c/part_c_stuck_report.txt).")
    for relative, caption in FIGURES:
        ui.image(relative, caption)
