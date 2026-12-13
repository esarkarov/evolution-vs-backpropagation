import re

import streamlit as st

from app import ui
from app.core import data
from app.tabs import part_b, part_c, part_d


def load():
    tanh, _, comparison = part_b.load()
    small, step = part_c.summary(), part_d.summary()
    bp, ea = tanh["bp"], tanh["ea"]
    single, big, every, first = (small[entry] for entry in ("bp", "ea1000", "restart_all", "restart_first"))
    step_bp, step_ea = step["bp_step"], step["ea_step"]
    return dict(
        ratio=data.amount(comparison["ert_ratio_ea_over_bp"]),
        bp_success=data.success(bp["successes"], bp["runs"]), bp_cost=data.cost(bp["ert"]),
        ea_success=data.success(ea["successes"], ea["runs"]), ea_cost=data.cost(ea["ert"]), runs=bp["runs"],
        single_success=data.success(single["successes"], single["units"]), small_runs=single["units"],
        restarts=re.search(r"groups of (\d+)", every["seeds"]).group(1),
        restart_success=data.success(every["successes"], every["units"]),
        restart_successes=every["successes"], restart_units=every["units"],
        restart_all_cost=data.cost(every["ert"]), restart_first_cost=data.cost(first["ert"]),
        population=re.search(r"population (\d+)", big["label"]).group(1),
        big_success=data.success(big["successes"], big["units"]), big_cost=data.cost(big["ert"]),
        step_bp_success=data.success(step_bp["successes"], step_bp["runs"]), step_bp_successes=step_bp["successes"],
        step_ea_success=data.success(step_ea["successes"], step_ea["runs"]), step_ea_successes=step_ea["successes"],
        step_ea_cost=data.cost(step_ea["ert"]), step_runs=step_ea["runs"])


def results_table(n):
    return [
        {"Case": f"Standard network (Part B, {n['runs']} seeds)",
         "Backpropagation": f"{n['bp_success']}, expected running time {n['bp_cost']}",
         "Evolutionary algorithm": f"{n['ea_success']}, expected running time {n['ea_cost']}",
         "Reading": f"Backpropagation is {n['ratio']} times cheaper."},
        {"Case": f"Harder 2-2-2 network (Part C, {n['small_runs']} seeds)",
         "Backpropagation": f"Single run: {n['single_success']}. With {n['restarts']} restarts: {n['restart_success']}, "
                            f"expected running time {n['restart_all_cost']} if all {n['restarts']} run, "
                            f"{n['restart_first_cost']} if stopped at first success",
         "Evolutionary algorithm": f"Population {n['population']}: {n['big_success']}, "
                                   f"expected running time {n['big_cost']}",
         "Reading": "Which is cheaper depends on how restart cost is counted."},
        {"Case": f"Step neurons (Part D, {n['step_runs']} seeds)",
         "Backpropagation": n["step_bp_success"],
         "Evolutionary algorithm": f"{n['step_ea_success']}, expected running time {n['step_ea_cost']}",
         "Reading": "Only the evolutionary algorithm can train the hidden layer."},
    ]


def statements(n):
    return [
        f"Choose backpropagation when the gradient is cheap and reliable: on the standard network it was {n['ratio']} "
        "times cheaper and equally accurate.",
        "Consider evolution when there is no usable gradient: with step neurons backpropagation succeeded "
        f"{n['step_bp_successes']} times in {n['step_runs']} and the evolutionary algorithm {n['step_ea_successes']} "
        f"times in {n['step_runs']}.",
        f"The cost: far more computing ({n['ratio']} times on the standard network) and no guarantee of success "
        f"({n['step_ea_successes']} out of {n['step_runs']}). On the harder network, backpropagation with restarts "
        f"reached {n['restart_successes']} out of {n['restart_units']}, so evolution is not always the only option.",
        f"Limits: two small networks (2-4-2 and 2-2-2) on one dataset, {n['runs']} seeds per method "
        f"({n['step_runs']} in Part D).",
    ]


def show():
    ui.statement("When would we choose evolution over backpropagation, and at what cost?")
    numbers = ui.guard(load)
    if not numbers:
        return
    st.markdown("**What we measured**")
    ui.table(results_table(numbers))
    for text in statements(numbers):
        st.markdown(text)
