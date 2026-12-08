from experiments import common

import argparse
import sys

import numpy as np
from scipy.stats import binomtest

from experiments.part_b import run as part_b
from experiments.part_d import run as part_d
from experiments.part_d import movement as part_d_movement
from experiments.part_b import stats

RUNS = 20
TARGET = 0.99
ENTRIES = ("bp_step", "ea_step", "bp_frozen", "bp_ste", "tanh_bp", "tanh_ea")
LABELS = {**part_d.LABELS, "tanh_bp": "Reference: Part B backpropagation, tanh (seeds 0-19 of the saved runs)",
          "tanh_ea": "Reference: Part B EA, tanh (seeds 0-19 of the saved runs)"}
SUMMARY = common.RESULTS / "part_d" / "part_d_summary.csv"
REPORT = common.RESULTS / "part_d" / "part_d_report.txt"


def median_of(values):
    ordered = np.sort(np.asarray(values, float))
    if len(ordered) != RUNS:
        raise ValueError(f"expected {RUNS} values")
    return float((ordered[RUNS // 2 - 1] + ordered[RUNS // 2]) / 2)


def entry_stats(rows):
    if len(rows) != RUNS:
        raise ValueError(f"expected {RUNS} runs, found {len(rows)}")
    success = np.array([r["success"] == "1" for r in rows])
    spent = np.array([int(r["cost_spent"]) for r in rows], float)
    accuracy = [float(r["best_valid_acc"]) for r in rows]
    k = int(success.sum())
    interval = binomtest(k, RUNS).proportion_ci(confidence_level=0.95, method="exact")
    result = dict(runs=RUNS, successes=k, success_rate=k / RUNS, rate_low=interval.low, rate_high=interval.high,
                  median_valid=median_of(accuracy), min_valid=min(accuracy), max_valid=max(accuracy),
                  stops={s: sum(r["stop_reason"] == s for r in rows) for s in ("target", "patience", "budget")})
    if k:
        result["ert"] = float(common.ert(spent, success))
        result["ert_low"], result["ert_high"] = common.bootstrap_ert(spent, success, stats.BOOTSTRAP_SEED, stats.RESAMPLES)
    else:
        result["ert"] = result["ert_low"] = result["ert_high"] = None
    return result


def load_rows(log=part_d.SOURCE_LOG, reference_log=part_b.SOURCE_LOG):
    done = part_d.completed(log, "main")
    missing = [(c, s) for c in part_d.CONFIGS for s in part_d.OFFICIAL_SEEDS if (c, s) not in done]
    if missing:
        sys.exit(f"official runs are missing from {log}: {missing}")
    rows = {c: [done[c, s] for s in part_d.OFFICIAL_SEEDS] for c in part_d.CONFIGS}
    reference = part_b.completed(reference_log)
    for name, method in (("tanh_bp", "bp"), ("tanh_ea", "ea")):
        rows[name] = [reference[method, s] for s in part_d.OFFICIAL_SEEDS]
    return rows


def check_histories(rows, folder=part_d.SOURCE_RUNS):
    for config in part_d.CONFIGS:
        for row in rows[config]:
            with np.load(part_d.run_path(folder, config, int(row["seed"]))) as data:
                history = data["history"]
            cost = stats.cost_to_target(history, TARGET)
            logged = float(row["cost_to_target"]) if row["cost_to_target"] != "" else np.inf
            if len(history) != int(row["history_rows"]) or cost != logged:
                raise RuntimeError(f"saved history of {config} seed {row['seed']} does not match the log")


def verified_properties(rows, movement):
    by = {(m["config"], m["group"]): m for m in movement}
    result = {}
    for config in ("bp_step", "bp_frozen"):
        flags_ok = all(r["hidden_unchanged"] == "1" for r in rows[config])
        hidden_equal = all(by[config, g]["seeds_exactly_unchanged"] == RUNS for g in ("Wih", "bh"))
        output_moved = all(by[config, g]["seeds_changed"] == RUNS for g in ("Who", "bo"))
        result[config] = bool(flags_ok and hidden_equal and output_moved)
    return result


def hypotheses(table, movement):
    by = {(m["config"], m["group"]): m for m in movement}
    all_moved = lambda config, groups: all(by[config, g]["seeds_changed"] == RUNS for g in groups)
    step, frozen, ea, ste = (table[c]["median_valid"] for c in ("bp_step", "bp_frozen", "ea_step", "bp_ste"))
    return [
        ("D-H1", "step backpropagation succeeds in fewer than 20 of 20 runs, while Part B tanh backpropagation succeeds "
                 "in 20 of 20 on the same seeds",
         table["bp_step"]["successes"] < RUNS and table["tanh_bp"]["successes"] == RUNS,
         f"{table['bp_step']['successes']}/20 against {table['tanh_bp']['successes']}/20"),
        ("D-H2", "the frozen-hidden tanh control has a higher median kept validation accuracy than step backpropagation",
         frozen > step, f"{frozen:.3f} against {step:.3f}"),
        ("D-H3", "the step EA changes all four weight groups relative to the nearest initial member in all 20 seeds (a "
                 "proxy), and has a higher median kept validation accuracy than step backpropagation",
         bool(all_moved("ea_step", part_d_movement.GROUPS) and ea > step),
         f"groups changed in {min(by['ea_step', g]['seeds_changed'] for g in part_d_movement.GROUPS)} to "
         f"{max(by['ea_step', g]['seeds_changed'] for g in part_d_movement.GROUPS)} of 20 seeds; median {ea:.3f} against {step:.3f}"),
        ("D-H4 (bonus, exploratory)", "straight-through backpropagation changes Wih and bh in all 20 seeds and has a higher "
                                      "median kept validation accuracy than step backpropagation",
         bool(all_moved("bp_ste", ("Wih", "bh")) and ste > step),
         f"Wih and bh changed in {by['bp_ste', 'Wih']['seeds_changed']} and {by['bp_ste', 'bh']['seeds_changed']} of 20 seeds; "
         f"median {ste:.3f} against {step:.3f}"),
    ]


def show(value, digits=3):
    return "not defined" if value is None else f"{value:,.{digits}f}"


def describe(table, movement, verified, verdicts, tuned_lr=None):
    lines = ["Part D: step neurons in the hidden layer, 2-4-2 network, Part B settings, target validation accuracy >= 0.99.",
             "20 seeds per method (seeds 0-19). Kept network = best validation accuracy. Reference rows are the first 20 seeds "
             "of the saved Part B runs, not rerun. No test data is used in this report.",
             "Intervals: exact (Clopper-Pearson) 95% for success rates; bootstrap 95% for ERT (10,000 resamples, "
             "default_rng(100)); failures cost their full spend. ERT is not defined when no run succeeds."]
    if tuned_lr is not None:
        lines.append(f"Straight-through (bonus): the learning rate tuned on seeds 100-109 (highest median best validation accuracy, "
                     f"ties to the lower rate) is {tuned_lr}, equal to the default {part_d.DEFAULT_STE_LR}. The default and tuned runs on "
                     "seeds 0-19 were compared run by run and are identical (history, weights and every logged field), so they are "
                     "one set of runs and one row.")
    lines.append("")
    for name in ENTRIES:
        t = table[name]
        lines.append(f"{LABELS[name]}: success {t['successes']}/20 ({t['success_rate']:.2f}, exact 95% {t['rate_low']:.2f}-{t['rate_high']:.2f})")
        ert = "not defined" if t["ert"] is None else f"{t['ert']:,.1f} (bootstrap 95% {t['ert_low']:,.1f} to {t['ert_high']:,.1f})"
        lines.append(f"  ERT {ert}; kept validation accuracy: median {t['median_valid']:.3f}, minimum {t['min_valid']:.3f}, "
                     f"maximum {t['max_valid']:.3f}; stops {t['stops']}")
    lines += ["", "Verified properties (checked on every run; a failure would be a bug, not a result):"]
    lines.append(f"  P1 step backpropagation: Wih and bh exactly equal to their initial values and Who, bo changed in all 20 seeds: "
                 f"{'verified' if verified['bp_step'] else 'NOT VERIFIED'}")
    lines.append(f"  P2 frozen-hidden tanh control: the same: {'verified' if verified['bp_frozen'] else 'NOT VERIFIED'}")
    lines += ["", "Weight movement, median L2 distance (seeds changed of 20). EA: distance to the nearest initial member, a proxy "
              "that does not establish ancestry:"]
    for m in movement:
        lines.append(f"  {m['config']:<10} {m['group']:<4} median {m['median_l2']:.4f}, changed {m['seeds_changed']} of {m['runs']}")
    lines += ["", "Hypotheses (fixed before the runs in experiments/part_d_protocol.md):"]
    for name, text, held, evidence in verdicts:
        lines.append(f"  {name}: {text}: {'held' if held else 'not held'} ({evidence})")
    return lines


def tables(table):
    rows = []
    for name in ENTRIES:
        t = table[name]
        rows.append(dict(entry=name, label=LABELS[name], seeds="0-19", runs=t["runs"], successes=t["successes"],
                         success_rate=t["success_rate"], rate_ci_low=t["rate_low"], rate_ci_high=t["rate_high"],
                         ert="" if t["ert"] is None else t["ert"], ert_ci_low="" if t["ert"] is None else t["ert_low"],
                         ert_ci_high="" if t["ert"] is None else t["ert_high"], median_valid_acc=t["median_valid"],
                         min_valid_acc=t["min_valid"], max_valid_acc=t["max_valid"],
                         stops_target=t["stops"]["target"], stops_patience=t["stops"]["patience"],
                         stops_budget=t["stops"]["budget"]))
    return rows


def analyse(rows, movement_rows):
    table = {name: entry_stats(rows[name]) for name in ENTRIES}
    movement = part_d_movement.summarise(movement_rows)
    verified = verified_properties(rows, movement)
    return table, movement, verified, hypotheses(table, movement)


def report():
    common.refuse_existing(SUMMARY, REPORT)
    commit = part_d.guard()
    rows = load_rows()
    part_d.require_identical_ste(rows, part_d.SOURCE_RUNS)
    check_histories(rows)
    modules = part_d.load_part_d()
    movement_rows = part_d_movement.collect(modules, part_d.REPORTED, part_d.OFFICIAL_SEEDS, part_d.SOURCE_RUNS)
    table, movement, verified, verdicts = analyse(rows, movement_rows)
    if not verified["bp_step"]:
        print("WARNING: property P1 is not verified; stop and investigate before using any number", file=sys.stderr)
    lines = describe(table, movement, verified, verdicts, part_d.selected_ste_lr())
    lines += ["", "Cost to target recomputed from the saved full histories and equal to the log.", f"Analysed at commit {commit}."]
    part_b.write_table(SUMMARY, tables(table))
    common.write_new(REPORT, "\n".join(lines) + "\n")
    print("\n".join(lines))


def made_up_rows(config, accuracies, spent=None, successes=None):
    rows = []
    for seed, accuracy in enumerate(accuracies):
        ok = accuracy >= TARGET if successes is None else successes[seed]
        rows.append(dict(config=config, seed=str(seed), success="1" if ok else "0", cost_spent=str(spent or 1000 + seed),
                         cost_to_target=str(500 + seed) if ok else "", best_valid_acc=str(accuracy),
                         stop_reason="target" if ok else "patience", hidden_unchanged="1"))
    return rows


def selftest():
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    check(median_of(list(range(20))) == 9.5, "the median of 20 values averages the 10th and 11th")
    rows = made_up_rows("x", [0.9] * 14 + [0.995] * 6)
    t = entry_stats(rows)
    check(t["successes"] == 6 and abs(t["success_rate"] - 0.3) < 1e-12 and t["min_valid"] == 0.9 and t["median_valid"] == 0.9,
          "success count, rate, minimum and median of made-up runs")
    check(t["rate_low"] < 0.3 < t["rate_high"] and abs(t["rate_low"] - 0.1189) < 1e-3, "exact 95% interval for 6 of 20 (Clopper-Pearson 0.119-0.543)")
    check(abs(t["ert"] - sum(1000 + i for i in range(20)) / 6) < 1e-9 and t["ert_low"] <= t["ert"] <= t["ert_high"],
          "ERT charges failures their full spend and the bootstrap interval brackets it")
    none = entry_stats(made_up_rows("x", [0.9] * 20))
    check(none["ert"] is None and none["successes"] == 0, "ERT is not defined with no success")
    try:
        entry_stats(rows[:19])
        check(False, "19 runs refused")
    except ValueError:
        check(True, "fewer than 20 runs are refused")

    table = {n: entry_stats(made_up_rows(n, a)) for n, a in (("bp_step", [0.9] * 20), ("ea_step", [0.93] * 20),
                                                              ("bp_frozen", [0.92] * 20), ("bp_ste", [0.91] * 20),
                                                              ("tanh_bp", [0.995] * 20), ("tanh_ea", [0.995] * 20))}
    summary = lambda config, groups, changed, unchanged: [dict(config=config, group=g, runs=20, seeds_changed=changed(g),
                                                               seeds_exactly_unchanged=unchanged(g), median_l2=1.0,
                                                               min_l2=0.0, max_l2=1.0, median_max_abs=1.0, reference="r") for g in groups]
    G = part_d_movement.GROUPS
    movement = (summary("bp_step", G, lambda g: 20 if g in ("Who", "bo") else 0, lambda g: 0 if g in ("Who", "bo") else 20)
                + summary("bp_frozen", G, lambda g: 20 if g in ("Who", "bo") else 0, lambda g: 0 if g in ("Who", "bo") else 20)
                + summary("ea_step", G, lambda g: 20, lambda g: 0) + summary("bp_ste", G, lambda g: 20, lambda g: 0))
    rows_all = {n: made_up_rows(n, [0.9] * 20) for n in ("bp_step", "bp_frozen")}
    check(verified_properties(rows_all, movement) == dict(bp_step=True, bp_frozen=True), "properties verified when hidden groups are exactly unchanged")
    moved = [dict(m, seeds_exactly_unchanged=19) if m["config"] == "bp_step" and m["group"] == "Wih" else m for m in movement]
    check(verified_properties(rows_all, moved)["bp_step"] is False, "one changed hidden weight breaks the verified property")
    verdicts = hypotheses(table, movement)
    check([v[2] for v in verdicts] == [True, True, True, True], "all four hypotheses held on made-up data built to hold")
    table["bp_frozen"]["median_valid"] = 0.85
    check(hypotheses(table, movement)[1][2] is False, "H2 not held when the control is not better")
    movement_bad = [dict(m, seeds_changed=19) if m["config"] == "ea_step" and m["group"] == "bh" else m for m in movement]
    check(hypotheses(table, movement_bad)[2][2] is False, "H3 not held when one group did not change in one seed")
    check(len(describe(table, part_d_movement.summarise([]), dict(bp_step=True, bp_frozen=True), verdicts)) > 10, "report text is produced")
    print("part D statistics passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="report", choices=("report", "selftest"))
    {"report": report, "selftest": selftest}[parser.parse_args().command]()
