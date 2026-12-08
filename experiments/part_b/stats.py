from experiments import common

import argparse
from math import erfc, sqrt

import numpy as np
from scipy.stats import mannwhitneyu

from experiments.part_b import run as part_b

TARGET = 0.99
RUN_COUNT = 30
ALPHA = 0.05
RESAMPLES = 10_000
BOOTSTRAP_SEED = 100
EFFECTS = ((0.71, "large"), (0.64, "medium"), (0.56, "small"))
SUMMARY = common.RESULTS / "part_b" / "part_b_summary.csv"
COMPARISON = common.RESULTS / "part_b" / "part_b_comparison.csv"
REPORT = common.RESULTS / "part_b" / "part_b_report.txt"


def cost_to_target(history, target):
    hit = np.flatnonzero(history[:, 2] >= target)
    return history[hit[0], 0] if len(hit) else np.inf


def median_quartiles(values):
    ordered = np.sort(np.asarray(values, float))
    if len(ordered) != RUN_COUNT:
        raise ValueError(f"the rank rule is defined for {RUN_COUNT} values")
    return float((ordered[14] + ordered[15]) / 2), float(ordered[7]), float(ordered[22])


def pdf_ranks(x):
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        tie = x == v
        r[tie] = r[tie].mean()
    return r


def pdf_mann_whitney(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    x = np.concatenate([a, b])
    r = pdf_ranks(x)
    U = r[:n1].sum() - n1 * (n1 + 1) / 2
    _, t = np.unique(x, return_counts=True)
    var = n1 * n2 / 12 * ((n1 + n2 + 1) - (t**3 - t).sum() / ((n1 + n2) * (n1 + n2 - 1)))
    z = (abs(U - n1 * n2 / 2) - 0.5) / sqrt(var)
    return U, erfc(z / sqrt(2))


def pdf_a12(a, b):
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None, :]
    return np.mean((a < b) + 0.5 * (a == b))


def effect_size(a12):
    distance = round(max(a12, 1 - a12), 12)
    return next((name for threshold, name in EFFECTS if distance >= threshold), "negligible")


def compare_costs(first, second):
    if len(np.unique(np.concatenate([first, second]))) == 1:
        return None
    result = mannwhitneyu(first, second, alternative="two-sided", method="asymptotic", use_continuity=True)
    U, p = pdf_mann_whitney(first, second)
    a12 = float(pdf_a12(first, second))
    if result.statistic != U or not np.isclose(result.pvalue, min(p, 1.0), rtol=1e-9, atol=0):
        raise RuntimeError(f"SciPy ({result.statistic}, {result.pvalue}) differs from the PDF code ({U}, {p})")
    pairs = len(first) * len(second)
    if not np.isclose(a12, 1 - U / pairs, rtol=0, atol=1e-12):
        raise RuntimeError(f"A12 = {a12} differs from 1 - U/{pairs} = {1 - U / pairs}")
    return dict(U=float(result.statistic), p=float(result.pvalue), a12=a12, pairs=pairs, effect=effect_size(a12))


def resampled_ert(rng, spent, success):
    index = rng.integers(0, len(spent), (RESAMPLES, len(spent)))
    totals = spent[index].sum(axis=1)
    counts = success[index].sum(axis=1)
    return np.divide(totals, counts, out=np.full(RESAMPLES, np.inf), where=counts > 0)


def percentile_interval(values):
    ordered = np.sort(values)
    return tuple(float(ordered[int(np.ceil(q * len(ordered))) - 1]) for q in (0.025, 0.975))


def analyse(histories, target=TARGET):
    methods = {}
    arrays = {}
    for method, runs in histories.items():
        costs = np.array([cost_to_target(h, target) for h in runs])
        success = np.isfinite(costs)
        spent = np.where(success, costs, [h[-1, 0] for h in runs])
        arrays[method] = costs, spent, success.astype(float)
        methods[method] = dict(runs=len(runs), successes=int(success.sum()), success_rate=float(success.mean()))
    result = dict(target=target, methods=methods, any_success=any(m["successes"] for m in methods.values()))
    if not result["any_success"]:
        return result
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resampled = {}
    for method in part_b.METHODS:
        costs, spent, success = arrays[method]
        median, q1, q3 = median_quartiles(costs)
        resampled[method] = resampled_ert(rng, spent, success)
        low, high = percentile_interval(resampled[method])
        methods[method].update(ert=float(common.ert(spent, success)), ert_ci_low=low, ert_ci_high=high,
                               median=median, q1=q1, q3=q3, total_cost=int(spent.sum()))
    bp, ea = methods["bp"], methods["ea"]
    result["test"] = compare_costs(arrays["bp"][0], arrays["ea"][0])
    with np.errstate(invalid="ignore"):
        ratios = resampled["ea"] / resampled["bp"]
    undefined = int(np.isnan(ratios).sum())
    finite = np.isfinite(bp["ert"]) and np.isfinite(ea["ert"])
    result["ert_ratio"] = ea["ert"] / bp["ert"] if finite else None
    result["ert_ratio_ci"] = percentile_interval(ratios) if finite and not undefined else None
    result["undefined_resamples"] = undefined
    medians = np.isfinite(bp["median"]) and np.isfinite(ea["median"])
    result["median_ratio"] = ea["median"] / bp["median"] if medians else None
    test = result["test"]
    result["supported"] = bool(test and test["p"] < ALPHA and test["a12"] > 0.5)
    return result


def show(value, digits=1):
    return "not reached" if value is None or not np.isfinite(value) else f"{value:,.{digits}f}"


def headline(result):
    names = {m: f"{v['successes']}/{v['runs']}" for m, v in result["methods"].items()}
    rates = f"success rates: backpropagation {names['bp']}, EA {names['ea']}"
    ratio = result["ert_ratio"]
    if ratio is None:
        return f"The ERT ratio cannot be computed because a method has no successes ({rates})."
    cheaper, dearer, factor = ("Backpropagation", "the EA", ratio) if ratio >= 1 else ("The EA", "backpropagation",
                                                                                      1 / ratio)
    interval = result["ert_ratio_ci"]
    if interval is None:
        text = f"interval not reported: {result['undefined_resamples']} resamples have no success in either method"
    else:
        low, high = interval if ratio >= 1 else (1 / interval[1] if interval[1] else np.inf,
                                                 1 / interval[0] if interval[0] else np.inf)
        text = f"bootstrap 95% interval {show(low)} to {show(high)}"
    return f"{cheaper} is {factor:,.1f} times cheaper than {dearer} by ERT ({text}; {rates})."


def describe(result):
    lines = [f"Part B, target: validation accuracy >= {result['target']}, {RUN_COUNT} seeds (0-29) per method.",
             "Cost unit: one pass over the training set. Failed runs have infinite cost to target.", ""]
    for method, values in result["methods"].items():
        lines.append(f"{part_b.NAMES[method]}: success rate {values['successes']}/{values['runs']} "
                     f"({values['success_rate']:.3f})")
        if result["any_success"]:
            lines.append(f"  ERT {show(values['ert'])} (bootstrap 95% {show(values['ert_ci_low'])} to "
                         f"{show(values['ert_ci_high'])})")
            lines.append(f"  cost to target: median {show(values['median'])}, interquartile range "
                         f"{show(values['q1'])} to {show(values['q3'])}")
            lines.append(f"  total cost spent {values['total_cost']:,}")
    if not result["any_success"]:
        return lines + ["", "No run reached the target, so only success rates are reported."]
    test = result["test"]
    lines.append("")
    if test is None:
        lines.append("Mann-Whitney U test not defined: all 60 costs are equal.")
    else:
        wins = test["a12"] * test["pairs"]
        lines.append(f"Mann-Whitney U (two-sided, normal approximation, tie and continuity corrections): "
                     f"U = {test['U']:g}, p = {test['p']:.2g}; cross-checked against the PDF code.")
        lines.append(f"A12 = {test['a12']:.3f} = 1 - U/{test['pairs']}: a random backpropagation run reaches the "
                     f"target more cheaply than a random EA run in {wins:g} of {test['pairs']} pairs (ties count "
                     f"half). Effect size: {test['effect']} (Lecture 5 thresholds).")
    lines += ["", f"Headline: {headline(result)}",
              f"Secondary: ratio of median costs to target, EA over backpropagation: {show(result['median_ratio'])}",
              f"Hypothesis (backpropagation reaches the target more cheaply than the EA; p < {ALPHA} and A12 > 0.5): "
              f"{'supported' if result['supported'] else 'not supported'}",
              f"Bootstrap: {RESAMPLES:,} resamples per method, default_rng({BOOTSTRAP_SEED})."]
    return lines


def tables(result):
    summary = []
    for method, values in result["methods"].items():
        row = dict(method=method, target=result["target"], seeds="0-29")
        for key in ("runs", "successes", "success_rate", "ert", "ert_ci_low", "ert_ci_high", "median", "q1", "q3",
                    "total_cost"):
            value = values.get(key, "")
            row[key] = "not reached" if value != "" and not np.isfinite(value) else value
        summary.append(row)
    test = result.get("test") or {}
    ratio, interval, medians = (result.get(k) for k in ("ert_ratio", "ert_ratio_ci", "median_ratio"))
    comparison = dict(target=result["target"], seeds_per_method="0-29", U=test.get("U", ""), p=test.get("p", ""),
                      a12=test.get("a12", ""), effect=test.get("effect", ""),
                      ert_ratio_ea_over_bp="" if ratio is None else ratio,
                      ert_ratio_ci_low="" if interval is None else interval[0],
                      ert_ratio_ci_high="" if interval is None else interval[1],
                      median_ratio_ea_over_bp="" if medians is None else medians,
                      resamples=RESAMPLES, bootstrap_seed=BOOTSTRAP_SEED, alpha=ALPHA,
                      hypothesis_supported=result.get("supported", ""))
    return summary, [comparison]


def report():
    commit = part_b.guard()
    common.refuse_existing(SUMMARY, COMPARISON, REPORT)
    runs = part_b.load_runs()
    result = analyse({m: [r["history"] for r in runs[m]] for m in part_b.METHODS})
    summary, comparison = tables(result)
    part_b.write_table(SUMMARY, summary)
    part_b.write_table(COMPARISON, comparison)
    run_commits = sorted({r["row"]["git_commit"] for m in part_b.METHODS for r in runs[m]})
    lines = describe(result) + ["", f"Runs made at commit {', '.join(run_commits)}; analysed at {commit}."]
    common.write_new(REPORT, "\n".join(lines) + "\n")
    print("\n".join(lines))


def made_up(costs, spent=3000.0):
    histories = []
    for cost in costs:
        if np.isfinite(cost):
            rows = [(0.5 * cost, 0.5, 0.9), (cost, 0.3, 0.99)]
        else:
            rows = [(0.5 * spent, 0.5, 0.9), (spent, 0.4, 0.95)]
        histories.append(np.array(rows))
    return histories


def selftest():
    passed = []

    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        passed.append(message)
        print(f"  ok  {message}")

    numbers = np.arange(1.0, 31.0)
    check(median_quartiles(numbers[::-1]) == (15.5, 8.0, 23.0), "median and quartiles of 1..30 are 15.5, 8, 23")

    def with_failures(count):
        return median_quartiles(np.r_[numbers[:30 - count], np.full(count, np.inf)])

    check(np.isfinite(with_failures(7)).all(), "7 failures: median and quartiles stay finite")
    check(with_failures(8)[2] == np.inf and np.isfinite(with_failures(8)[0]), "8 failures: upper quartile infinite")
    check(np.isfinite(with_failures(14)[0]), "14 failures: median finite")
    check(with_failures(15)[0] == np.inf, "15 failures: median infinite, not nan")
    check(cost_to_target(np.array([(3, 1, 0.9), (6, 1, 0.99), (9, 1, 0.995)]), 0.99) == 6, "first row at target")
    check(cost_to_target(np.array([(3, 1, 0.9)]), 0.99) == np.inf, "a run that misses the target costs infinity")
    check(198 / 200 >= TARGET > 197 / 200, "198 of 200 correct reaches the target, 197 does not")

    rng = np.random.default_rng(1)
    trials = 0
    for _ in range(300):
        first, second = (rng.integers(1, rng.integers(3, 60), 30).astype(float) for _ in range(2))
        first[rng.random(30) < rng.random()] = np.inf
        second[rng.random(30) < rng.random()] = np.inf
        test = compare_costs(first, second)
        if test is None:
            continue
        above = sum((x > y) + 0.5 * (x == y) for x in first for y in second)
        if test["U"] != above:
            raise AssertionError("U differs from the pair count")
        trials += 1
    check(trials > 290, f"{trials} random samples with ties and failures: SciPy, PDF code, pair count, A12 agree")
    low, high = np.arange(1.0, 31.0), np.arange(101.0, 131.0)
    apart = compare_costs(low, high)
    check(apart["U"] == 0 and apart["a12"] == 1.0 and apart["p"] < 1e-9, "complete separation: U = 0, A12 = 1")
    swapped = compare_costs(high, low)
    check(swapped["U"] == 900 and swapped["a12"] == 0.0 and np.isclose(swapped["p"], apart["p"]),
          "swapped samples mirror U and A12 with the same p")
    same = compare_costs(low, low.copy())
    check(same["a12"] == 0.5 and same["p"] == 1.0 and pdf_mann_whitney(low, low)[1] > 1,
          "identical samples: p = 1, where the unclipped PDF formula exceeds 1")
    check(compare_costs(np.full(30, np.inf), np.full(30, np.inf)) is None, "all costs equal: no test")
    check([effect_size(v) for v in (0.5, 0.56, 0.64, 0.71, 1.0, 0.44, 0.36, 0.29, 0.0)]
          == ["negligible", "small", "medium", "large", "large", "small", "medium", "large", "large"],
          "effect size thresholds apply in both directions")

    bp = np.r_[np.full(20, 10.0), np.full(10, np.inf)]
    result = analyse(dict(bp=made_up(bp, spent=100.0), ea=made_up(np.full(30, 1000.0))))
    values = result["methods"]["bp"]
    check(values["ert"] == (20 * 10 + 10 * 100) / 20 and values["successes"] == 20, "ERT counts failures in full")
    check(result["ert_ratio"] == 1000 / values["ert"] and result["median_ratio"] == 100.0, "ratios EA over bp")
    check(result["ert_ratio_ci"][0] <= result["ert_ratio"] <= result["ert_ratio_ci"][1], "ratio inside its interval")
    again = analyse(dict(bp=made_up(bp, spent=100.0), ea=made_up(np.full(30, 1000.0))))
    check(again == result, "the same bootstrap seed gives the same result")
    constant = analyse(dict(bp=made_up(np.full(30, 10.0)), ea=made_up(np.full(30, 1000.0))))
    check(constant["ert_ratio"] == 100.0 and constant["ert_ratio_ci"] == (100.0, 100.0) and constant["supported"],
          "constant costs: ratio and interval equal 100")
    check("Backpropagation is 100.0 times cheaper" in headline(constant), "headline when backpropagation is cheaper")
    reverse = analyse(dict(bp=made_up(np.full(30, 1000.0)), ea=made_up(np.full(30, 10.0))))
    check("The EA is 100.0 times cheaper" in headline(reverse) and not reverse["supported"],
          "headline and verdict when the EA is cheaper")
    lost = analyse(dict(bp=made_up(np.full(30, 10.0)), ea=made_up(np.full(30, np.inf))))
    check(lost["methods"]["ea"]["ert"] == np.inf and lost["ert_ratio"] is None and lost["median_ratio"] is None
          and lost["test"]["a12"] == 1.0, "one method fails entirely: test runs, ERT and ratios not reached")
    check("not reached" in "\n".join(describe(lost)), "infinite values print as 'not reached'")
    nothing = analyse(dict(bp=made_up(np.full(30, np.inf)), ea=made_up(np.full(30, np.inf))))
    check(not nothing["any_success"] and "test" not in nothing and "ERT" not in "\n".join(describe(nothing)),
          "every run fails: success rates only")
    for case in (result, constant, reverse, lost, nothing):
        describe(case)
        tables(case)
    print(f"{len(passed)} checks passed on made-up data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="report", choices=("report", "selftest"))
    {"report": report, "selftest": selftest}[parser.parse_args().command]()
