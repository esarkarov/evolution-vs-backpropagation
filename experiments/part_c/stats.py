from experiments import common

import argparse

import numpy as np
from scipy.stats import binomtest

from experiments.part_b import run as part_b
from experiments.part_c import run as part_c
from experiments.part_b import stats

TARGET = 0.99
RUNS_PER_ENTRY = 30
GROUPS = 30
ENTRIES = ("bp", "ea30", "ea200", "ea1000", "restart_all", "restart_first")
LABELS = dict(bp="Backpropagation, single run", ea30="EA, population 30", ea200="EA, population 200",
              ea1000="EA, population 1000", restart_all="Backpropagation, 10 restarts (all 10 run)",
              restart_first="Backpropagation, 10 restarts (stop at first success)")
RATIOS = (("ea200", "restart_all"), ("ea1000", "restart_all"), ("ea200", "restart_first"), ("ea1000", "restart_first"))
SUMMARY = common.RESULTS / "part_c" / "part_c_summary.csv"
COMPARISON = common.RESULTS / "part_c" / "part_c_comparison.csv"
GROUP_TABLE = common.RESULTS / "part_c" / "part_c_groups.csv"
FAILED = common.RESULTS / "part_c" / "part_c_failed_runs.csv"
REPORT = common.RESULTS / "part_c" / "part_c_report.txt"


def seed_of(row):
    return int(row["seed"])


def run_arrays(rows):
    ordered = sorted(rows, key=seed_of)
    success = np.array([float(r["success"]) for r in ordered])
    spent = np.array([float(r["cost_spent"]) for r in ordered])
    cost = np.where(success == 1, [float(r["cost_to_target"] or 0) for r in ordered], np.inf)
    return dict(cost=cost, spent=spent, success=success, rows=ordered)


def group_stats(rows):
    ordered = sorted(rows, key=seed_of)
    if len(ordered) != part_c.GROUP_SIZE:
        raise ValueError(f"a group has {len(ordered)} runs")
    kept = min(ordered, key=lambda r: (-float(r["best_valid_acc"]), float(r["kept_train_rmse"]), seed_of(r)))
    successes = sum(r["success"] == "1" for r in ordered)
    if (float(kept["best_valid_acc"]) >= TARGET) != bool(successes):
        raise RuntimeError("the kept network and the runs disagree about success")
    total, running, first = sum(int(r["cost_spent"]) for r in ordered), 0, None
    for r in ordered:
        running += int(r["cost_spent"])
        if r["success"] == "1":
            first = running
            break
    return dict(first_seed=seed_of(ordered[0]), kept_seed=seed_of(kept), kept_valid_acc=float(kept["best_valid_acc"]),
                successes=successes, success=bool(successes), total_cost=total,
                first_success_cost=total if first is None else first,
                first_success_seed=next((seed_of(r) for r in ordered if r["success"] == "1"), ""))


def make_groups(rows):
    by_group = {}
    for r in rows:
        by_group.setdefault((seed_of(r) - part_c.RESTART_SEEDS[0]) // part_c.GROUP_SIZE, []).append(r)
    if sorted(by_group) != list(range(GROUPS)):
        raise ValueError("the restart runs do not form 30 groups")
    return [group_stats(by_group[g]) for g in range(GROUPS)]


def build_entries(rows_by_config):
    entries = {}
    for name in ("bp", "ea30", "ea200", "ea1000"):
        entries[name] = run_arrays(rows_by_config[name])
        if [seed_of(r) for r in entries[name]["rows"]] != list(part_c.OFFICIAL_SEEDS):
            raise ValueError(f"{name}: the seeds are not 0-29")
    groups = make_groups(rows_by_config["restart"])
    success = np.array([float(g["success"]) for g in groups])
    total = np.array([float(g["total_cost"]) for g in groups])
    first = np.array([float(g["first_success_cost"]) for g in groups])
    entries["restart_all"] = dict(cost=total, spent=total, success=success)
    entries["restart_first"] = dict(cost=np.where(success == 1, first, np.inf), spent=first, success=success)
    return entries, groups


def analyse(entries):
    rng = np.random.default_rng(stats.BOOTSTRAP_SEED)
    resampled, table = {}, {}
    for name in ENTRIES:
        e = entries[name]
        successes, n = int(e["success"].sum()), len(e["success"])
        resampled[name] = stats.resampled_ert(rng, e["spent"], e["success"])
        low, high = stats.percentile_interval(resampled[name])
        exact = binomtest(successes, n).proportion_ci(confidence_level=0.95, method="exact")
        median, q1, q3 = stats.median_quartiles(e["cost"])
        table[name] = dict(units=n, successes=successes, success_rate=successes / n, rate_low=float(exact.low),
                           rate_high=float(exact.high), ert=float(common.ert(e["spent"], e["success"])),
                           ert_low=low, ert_high=high, median=median, q1=q1, q3=q3, total_cost=int(e["spent"].sum()))
    ratios = {}
    for ea, restart in RATIOS:
        a, b = table[ea]["ert"], table[restart]["ert"]
        value = a / b if np.isfinite(a) and np.isfinite(b) else None
        with np.errstate(invalid="ignore"):
            draws = resampled[ea] / resampled[restart]
        interval = stats.percentile_interval(draws) if value is not None and not np.isnan(draws).any() else None
        ratios[ea, restart] = dict(ratio=value, interval=interval)
    return dict(table=table, ratios=ratios, hypotheses=hypotheses(table))


def hypotheses(table):
    rate = {name: table[name]["success_rate"] for name in ENTRIES}
    ert = {name: table[name]["ert"] for name in ENTRIES}
    monotone_fall = ert["ea30"] > ert["ea200"] > ert["ea1000"]
    return {
        "H1": ("single-run backpropagation succeeds in fewer than 30 of 30 runs", rate["bp"] < 1.0),
        "H2": ("EA success rate at population 30 is at least backpropagation's", rate["ea30"] >= rate["bp"]),
        "H3": ("EA success rate rises with population (non-decreasing, and 1000 above 30) while ERT does not fall "
               "monotonically", rate["ea30"] <= rate["ea200"] <= rate["ea1000"] and rate["ea1000"] > rate["ea30"]
               and not monotone_fall),
        "H4": ("10 restarts succeed in a larger share of groups than the single-run success rate",
               rate["restart_all"] > rate["bp"]),
        "H5": ("backpropagation with restarts (all 10 run) has a lower ERT than every EA population",
               ert["restart_all"] < min(ert["ea30"], ert["ea200"], ert["ea1000"])),
    }


def show(value, digits=1):
    return stats.show(value, digits)


def run_summary(rows_by_config):
    lines = []
    for name in ("bp", "ea30", "ea200", "ea1000"):
        rs = rows_by_config[name]
        reasons = {k: sum(r["stop_reason"] == k for r in rs) for k in ("target", "patience", "budget")}
        steps = np.median([int(r["history_rows"]) - (0 if name == "bp" else 1) for r in rs])
        unit = "epochs" if name == "bp" else "generations"
        lines.append(f"  {LABELS[name]}: stops {reasons}; median {steps:g} {unit} at the stop")
    rs = rows_by_config["restart"]
    reached = sum(r["success"] == "1" for r in rs)
    exact = binomtest(reached, len(rs)).proportion_ci(confidence_level=0.95, method="exact")
    reasons = {k: sum(r["stop_reason"] == k for r in rs) for k in ("target", "patience", "budget")}
    lines.append(f"  All {len(rs)} restart runs (seeds {part_c.RESTART_SEEDS[0]}-{part_c.RESTART_SEEDS[-1]}): "
                 f"{reached} reached the target ({reached / len(rs):.3f}, exact 95% {exact.low:.3f}-{exact.high:.3f}); "
                 f"stops {reasons}")
    return lines


def describe(result, rows_by_config):
    table = result["table"]
    lines = ["Part C: 2-2-2 network, Part B settings, target validation accuracy >= 0.99.",
             "Single runs and EA populations: 30 seeds (0-29) each. Restarts: 30 groups of 10 runs "
             f"(seeds {part_c.RESTART_SEEDS[0]}-{part_c.RESTART_SEEDS[-1]}). Population 30 is the main EA run.",
             "Intervals: exact (Clopper-Pearson) 95% for success rates; bootstrap 95% for ERT "
             f"({stats.RESAMPLES:,} resamples, default_rng({stats.BOOTSTRAP_SEED})). Failures cost their full spend.", ""]
    for name in ENTRIES:
        t = table[name]
        what = "group total cost" if name == "restart_all" else "cost to target"
        lines += [f"{LABELS[name]}: success {t['successes']}/{t['units']} ({t['success_rate']:.3f}, exact 95% "
                  f"{t['rate_low']:.3f}-{t['rate_high']:.3f})",
                  f"  ERT {show(t['ert'])} (bootstrap 95% {show(t['ert_low'])} to {show(t['ert_high'])}); {what}: "
                  f"median {show(t['median'])}, interquartile range {show(t['q1'])} to {show(t['q3'])}; "
                  f"total {t['total_cost']:,}"]
    lines += ["", "ERT ratios, EA over restarts (above 1: restarts cheaper); bootstrap 95% interval:"]
    for (ea, restart), r in result["ratios"].items():
        interval = "not reported" if r["interval"] is None else f"{show(r['interval'][0], 2)} to {show(r['interval'][1], 2)}"
        lines.append(f"  {LABELS[ea]} / {LABELS[restart]}: {show(r['ratio'], 2)} ({interval})")
    lines += ["", "Stops and steps:"] + run_summary(rows_by_config)
    lines += ["", "Hypotheses (H6 is in the stuck-run report):"]
    for key, (text, held) in result["hypotheses"].items():
        lines.append(f"  {key}: {text}: {'held' if held else 'not held'}")
    return lines


def tables(result, groups, rows_by_config):
    summary = []
    for name in ENTRIES:
        row = dict(entry=name, label=LABELS[name], seeds="0-29" if name in ("bp", "ea30", "ea200", "ea1000")
                   else f"{part_c.RESTART_SEEDS[0]}-{part_c.RESTART_SEEDS[-1]} in 30 groups of 10")
        for key, value in result["table"][name].items():
            row[key] = "not reached" if isinstance(value, float) and not np.isfinite(value) else value
        summary.append(row)
    comparison = []
    for (ea, restart), r in result["ratios"].items():
        interval = r["interval"]
        comparison.append(dict(numerator=ea, denominator=restart, ert_ratio="" if r["ratio"] is None else r["ratio"],
                               ci_low="" if interval is None else interval[0],
                               ci_high="" if interval is None else interval[1], resamples=stats.RESAMPLES,
                               bootstrap_seed=stats.BOOTSTRAP_SEED))
    group_rows = [dict(group=g, **{k: v for k, v in s.items()}) for g, s in enumerate(groups)]
    failed = [dict(seed=seed_of(r), best_valid_acc=float(r["best_valid_acc"]), stop_reason=r["stop_reason"],
                   cost_spent=int(r["cost_spent"]), kept_train_rmse=float(r["kept_train_rmse"]))
              for r in sorted(rows_by_config["bp"], key=seed_of) if r["success"] == "0"]
    return summary, comparison, group_rows, failed


def load_rows(log=part_c.SOURCE_LOG):
    done = part_c.completed(log, "main")
    rows = {c: [row for (config, _), row in done.items() if config == c] for c in part_c.CONFIGS}
    expected = {c: len(spec["seeds"]) for c, spec in part_c.CONFIGS.items()}
    short = {c: (len(rows[c]), n) for c, n in expected.items() if len(rows[c]) != n}
    if short:
        raise SystemExit(f"main runs are missing from {log} (found, expected): {short}")
    return rows


def check_histories(rows_by_config, folder=part_c.SOURCE_RUNS):
    checked = 0
    for config, rows in rows_by_config.items():
        for r in rows:
            with np.load(part_c.run_path(folder, config, int(r["seed"]))) as data:
                if int(data["history_step"]) != 1:
                    continue
                logged = float(r["cost_to_target"]) if r["success"] == "1" else np.inf
                if stats.cost_to_target(data["history"], TARGET) != logged:
                    raise RuntimeError(f"{config} seed {r['seed']}: cost to target differs from the log")
                checked += 1
    return checked


def report():
    commit = part_b.guard()
    common.refuse_existing(SUMMARY, COMPARISON, GROUP_TABLE, FAILED, REPORT)
    rows_by_config = load_rows()
    checked = check_histories(rows_by_config)
    entries, groups = build_entries(rows_by_config)
    result = analyse(entries)
    summary, comparison, group_rows, failed = tables(result, groups, rows_by_config)
    part_b.write_table(SUMMARY, summary)
    part_b.write_table(COMPARISON, comparison)
    part_b.write_table(GROUP_TABLE, group_rows)
    if failed:
        part_b.write_table(FAILED, failed)
    commits = sorted({r["git_commit"] for rows in rows_by_config.values() for r in rows})
    lines = describe(result, rows_by_config) + [
        "", f"Cost to target recomputed from {checked} saved full histories and equal to the log.",
        f"Runs made at commit {', '.join(commits)}; analysed at {commit}."]
    common.write_new(REPORT, "\n".join(lines) + "\n")
    print("\n".join(lines))


def made_up_rows(config, seeds, costs, accuracies=None, stops=None):
    rows = []
    for i, (seed, cost) in enumerate(zip(seeds, costs)):
        ok = np.isfinite(cost)
        accuracy = (accuracies[i] if accuracies else (0.995 if ok else 0.89))
        rows.append(dict(config=config, seed=str(seed), success="1" if ok else "0",
                         cost_to_target=str(int(cost)) if ok else "", cost_spent=str(int(cost) if ok else 1000),
                         best_valid_acc=str(accuracy), kept_train_rmse="0.3", history_rows="10",
                         stop_reason=(stops[i] if stops else ("target" if ok else "budget")), git_commit="made-up"))
    return rows


def selftest():
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    seeds = range(1000, 1010)
    costs = [50, np.inf, 20, 30, np.inf, 40, 10, np.inf, np.inf, 60]
    rows = made_up_rows("restart", seeds, costs)
    g = group_stats(rows)
    check(g["success"] and g["successes"] == 6 and g["total_cost"] == 50 + 20 + 30 + 40 + 10 + 60 + 4 * 1000,
          "group: success, number of successes, cost of all 10 runs")
    check(g["first_success_cost"] == 50 and g["first_success_seed"] == 1000, "first success is the first run in seed order")
    shuffled = group_stats(rows[::-1])
    check(shuffled == g, "the order of the rows does not matter")
    later = made_up_rows("restart", seeds, [np.inf, np.inf, 20, 30, np.inf, 40, 10, np.inf, np.inf, 60])
    check(group_stats(later)["first_success_cost"] == 1000 + 1000 + 20, "failed runs before the first success are paid")
    none = group_stats(made_up_rows("restart", seeds, [np.inf] * 10))
    check(not none["success"] and none["first_success_cost"] == none["total_cost"] == 10000, "no success: all cost")
    ties = made_up_rows("restart", seeds, costs, accuracies=[0.99, 0.995, 0.995, 0.99, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    ties[1]["kept_train_rmse"], ties[2]["kept_train_rmse"] = "0.2", "0.2"
    check(group_stats(ties)["kept_seed"] == 1001, "kept network: best validation, then train RMSE, then lowest seed")

    def config_rows(config, success_costs, base=0):
        return made_up_rows(config, [base + i for i in range(30)], success_costs)

    all_ok = [10.0] * 30
    rows_by_config = dict(bp=config_rows("bp", [10.0] * 20 + [np.inf] * 10), ea30=config_rows("ea30", [100.0] * 30),
                          ea200=config_rows("ea200", [200.0] * 30), ea1000=config_rows("ea1000", [400.0] * 30),
                          restart=[r for gi in range(30) for r in made_up_rows(
                              "restart", range(1000 + 10 * gi, 1010 + 10 * gi),
                              [10.0] * 3 + [np.inf] * 7 if gi < 29 else [np.inf] * 10)])
    entries, groups = build_entries(rows_by_config)
    result = analyse(entries)
    t = result["table"]
    check(t["bp"]["successes"] == 20 and t["bp"]["ert"] == (200 + 10 * 1000) / 20, "single-run ERT counts failures in full")
    check(t["restart_all"]["successes"] == 29 and t["restart_all"]["total_cost"] == 29 * (30 + 7000) + 10000,
          "restart groups: success count and total cost")
    check(np.isclose(t["restart_first"]["ert"], (29 * 10 + 10000) / 29), "stop-at-first-success ERT")
    check(0 < t["bp"]["rate_low"] < t["bp"]["success_rate"] < t["bp"]["rate_high"] < 1, "exact interval brackets the rate")
    check(t["ea30"]["rate_low"] > 0.88 and t["ea30"]["rate_high"] == 1.0, "exact interval for 30 of 30")
    check(analyse(entries) == result, "the bootstrap is reproducible")
    ratio = result["ratios"]["ea200", "restart_all"]
    check(np.isclose(ratio["ratio"], 200 / t["restart_all"]["ert"]) and ratio["interval"][0] <= ratio["ratio"]
          <= ratio["interval"][1], "ERT ratio and its interval")
    h = result["hypotheses"]
    check(h["H1"][1] and h["H2"][1] and h["H3"][1] is False and h["H4"][1] and h["H5"][1] is False,
          "hypothesis verdicts follow their definitions")
    lines = describe(result, rows_by_config)
    summary, comparison, group_rows, failed = tables(result, groups, rows_by_config)
    check(len(summary) == 6 and len(comparison) == 4 and len(group_rows) == 30 and len(failed) == 10
          and "not reached" in "\n".join(lines) + str(summary), "tables and report render, failures shown as not reached")
    bad = dict(rows_by_config, restart=rows_by_config["restart"][:-1])
    try:
        build_entries(bad)
    except ValueError:
        check(True, "an incomplete group is rejected")
    else:
        raise AssertionError("an incomplete group was accepted")
    print("part C statistics passed on made-up data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="report", choices=("report", "selftest"))
    {"report": report, "selftest": selftest}[parser.parse_args().command]()
