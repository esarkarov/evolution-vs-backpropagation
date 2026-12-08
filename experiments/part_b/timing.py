from experiments import common

import argparse
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from experiments.part_b import run as part_b
from experiments.part_b import stats

ROUNDS = 5
EXTRA_ROUNDS = 5
TOLERANCE = 1.2
WARMUP_SEED = 999
BENCHMARK_SEED = 999
BENCHMARK_CALLS = 6_000
LOG = common.RESULTS / "part_b" / "part_b_timing.csv"
SOURCE_LOG = common.SOURCE_RESULTS / "part_b" / "part_b_timing.csv"
PER_SEED = common.RESULTS / "part_b" / "part_b_timing_per_seed.csv"
SUMMARY = common.RESULTS / "part_b" / "part_b_timing_summary.csv"
REPORT = common.RESULTS / "part_b" / "part_b_timing_report.txt"
COLUMNS = ["timestamp", "session", "attempt", "round", "event", "method", "seed", "position", "seconds", "cost",
           "python_version", "numpy_version", "git_commit"]


def attempts_of(rows):
    attempts = {}
    for row in rows:
        if not row["attempt"]:
            continue
        number = int(row["attempt"])
        attempt = attempts.setdefault(number, dict(number=number, round=int(row["round"]), before=None, after=None,
                                                   runs={}, closed=False))
        if row["event"] == "bench_before":
            attempt["before"] = float(row["seconds"])
        elif row["event"] == "bench_after":
            attempt["after"] = float(row["seconds"])
        elif row["event"] == "run":
            attempt["runs"][row["method"], int(row["seed"])] = float(row["seconds"]), int(row["cost"])
        elif row["event"] == "interrupted":
            attempt["closed"] = True
    for attempt in attempts.values():
        attempt["complete"] = (attempt["after"] is not None and not attempt["closed"]
                               and len(attempt["runs"]) == len(part_b.METHODS) * len(part_b.SEEDS))
    return attempts


def judge(rows):
    attempts = attempts_of(rows)
    benchmarks = [float(r["seconds"]) for r in rows if r["event"].startswith("bench")]
    best = min(benchmarks, default=np.inf)
    complete = [a for _, a in sorted(attempts.items()) if a["complete"]]
    accepted = [a for a in complete if max(a["before"], a["after"]) <= TOLERANCE * best]
    finished = len(accepted) >= ROUNDS or len(complete) >= ROUNDS + EXTRA_ROUNDS
    met = len(accepted) >= ROUNDS
    chosen = accepted[:ROUNDS] if met else sorted(complete, key=lambda a: max(a["before"], a["after"]))[:ROUNDS]
    return dict(attempts=attempts, best=best, complete=complete, accepted=accepted, finished=finished, met=met,
                chosen=chosen if finished else [])


def method_order(seed, round_number):
    return part_b.METHODS if (seed + round_number - 1) % 2 == 0 else part_b.METHODS[::-1]


def collect(log, benchmark, timed, expected, commit, say=print):
    rows = part_b.read_rows(log)
    if any(r["event"] == "mismatch" for r in rows):
        sys.exit(f"{log} records a history that differs from the main run; investigate before timing again")
    session = max((int(r["session"]) for r in rows), default=0) + 1

    def record(event, **fields):
        row = dict(timestamp=part_b.timestamp(), session=session, event=event,
                   python_version=platform.python_version(), numpy_version=np.__version__, git_commit=commit,
                   **fields)
        part_b.append_row(log, COLUMNS, row)

    for attempt in judge(rows)["attempts"].values():
        if not attempt["complete"] and not attempt["closed"]:
            record("interrupted", attempt=attempt["number"], round=attempt["round"])
            say(f"attempt {attempt['number']} was interrupted; it is discarded and its round is redone")
    state = judge(part_b.read_rows(log))
    if state["finished"]:
        say("timing is already complete")
        return
    for method in part_b.METHODS:
        seconds, history = timed(method, WARMUP_SEED)
        record("warmup", method=method, seed=WARMUP_SEED, seconds=f"{seconds:.9f}", cost=int(history[-1, 0]))
    while not state["finished"]:
        number = max(state["attempts"], default=0) + 1
        round_number = len(state["complete"]) + 1
        where = dict(attempt=number, round=round_number)
        started = time.perf_counter()
        record("bench_before", seconds=f"{benchmark():.9f}", **where)
        for seed in part_b.SEEDS:
            for position, method in enumerate(method_order(seed, round_number), 1):
                seconds, history = timed(method, seed)
                same = np.array_equal(history, expected(method, seed))
                record("run" if same else "mismatch", method=method, seed=seed, position=position,
                       seconds=f"{seconds:.9f}", cost=int(history[-1, 0]), **where)
                if not same:
                    sys.exit(f"{method} seed {seed}: the timed history differs from the main run")
        record("bench_after", seconds=f"{benchmark():.9f}", **where)
        state = judge(part_b.read_rows(log))
        attempt = state["attempts"][number]
        say(f"round {round_number} (attempt {number}) took {time.perf_counter() - started:.0f} s; benchmarks "
            f"{attempt['before']:.3f} s and {attempt['after']:.3f} s, best {state['best']:.3f} s; "
            f"accepted so far {len(state['accepted'])}/{ROUNDS}, completed {len(state['complete'])}")


def summarise(rows):
    state = judge(rows)
    if not state["finished"]:
        sys.exit("timing is not complete; run it again to resume")
    per_seed, summary = [], []
    for method in part_b.METHODS:
        seconds, costs = [], []
        for seed in part_b.SEEDS:
            values = [a["runs"][method, seed] for a in state["chosen"]]
            if len({cost for _, cost in values}) != 1:
                raise RuntimeError(f"{method} seed {seed}: the cost differs between rounds")
            seconds.append(float(np.median([s for s, _ in values])))
            costs.append(values[0][1])
            per_seed.append(dict(method=method, seed=seed, rounds=len(values), median_seconds=seconds[-1],
                                 cost_spent=costs[-1]))
        median, q1, q3 = stats.median_quartiles(seconds)
        summary.append(dict(method=method, seeds="0-29", rounds=len(state["chosen"]), median_seconds=median,
                            q1_seconds=q1, q3_seconds=q3, total_seconds=sum(seconds), total_cost=sum(costs),
                            seconds_per_cost_unit=sum(seconds) / sum(costs),
                            slow_round_condition_met=state["met"]))
    return state, per_seed, summary


def describe(rows, state, summary):
    lines = ["Part B wall-clock time (secondary measure), 30 seeds (0-29) per method.",
             f"Per seed: median over {len(state['chosen'])} rounds. One process, one numerical library thread.",
             "Only the train/run_ea call is timed; it includes work that the cost unit does not count.", ""]
    for row in summary:
        lines.append(f"{part_b.NAMES[row['method']]}: median {row['median_seconds'] * 1000:.2f} ms, interquartile "
                     f"range {row['q1_seconds'] * 1000:.2f} to {row['q3_seconds'] * 1000:.2f} ms, total "
                     f"{row['total_seconds']:.3f} s for {row['total_cost']:,} cost units, "
                     f"{row['seconds_per_cost_unit'] * 1e6:.1f} microseconds per cost unit")
    lines.append("")
    if not state["met"]:
        lines.append(f"WARNING: fewer than {ROUNDS} rounds met the condition of {TOLERANCE} x the best benchmark. "
                     f"The {ROUNDS} rounds with the lowest benchmarks are used instead.")
    lines.append(f"Best benchmark {state['best']:.3f} s ({BENCHMARK_CALLS:,} fitness calls); limit "
                 f"{TOLERANCE * state['best']:.3f} s.")
    used = {a["number"] for a in state["chosen"]}
    for number, attempt in sorted(state["attempts"].items()):
        status = ("used" if number in used else "discarded, interrupted" if not attempt["complete"]
                  else "discarded, too slow" if attempt not in state["accepted"] else "not used")
        times = ", ".join("none" if v is None else f"{v:.3f} s" for v in (attempt["before"], attempt["after"]))
        lines.append(f"  attempt {number}, round {attempt['round']}: benchmarks {times}; {status}")
    warmups = [r for r in rows if r["event"] == "warmup"]
    lines.append(f"Warm-up runs on seed {WARMUP_SEED}, logged and excluded: {len(warmups)}.")
    for key in ("python_version", "numpy_version", "git_commit"):
        lines.append(f"{key}: {', '.join(sorted({r[key] for r in rows}))}")
    return lines


def report(log=SOURCE_LOG):
    part_b.guard()
    common.refuse_existing(PER_SEED, SUMMARY, REPORT)
    rows = part_b.read_rows(log)
    state, per_seed, summary = summarise(rows)
    part_b.write_table(PER_SEED, per_seed)
    part_b.write_table(SUMMARY, summary)
    lines = describe(rows, state, summary)
    common.write_new(REPORT, "\n".join(lines) + "\n")
    print("\n".join(lines))


def run():
    commit = part_b.guard()
    common.refuse_existing(PER_SEED, SUMMARY, REPORT)
    runs = part_b.load_runs()
    mlp, ea = common.load_project()
    functions = dict(bp=mlp.train, ea=ea.run_ea)
    genome = np.random.default_rng(BENCHMARK_SEED).normal(0, 1, ea.individual_size)

    def benchmark():
        started = time.perf_counter()
        for _ in range(BENCHMARK_CALLS):
            ea.fitness(genome, ea.train_set)
        return time.perf_counter() - started

    def timed(method, seed):
        function = functions[method]
        started = time.perf_counter()
        _, history = function(seed)
        return time.perf_counter() - started, history

    def expected(method, seed):
        return runs[method][seed]["history"]

    collect(LOG, benchmark, timed, expected, commit)
    report(LOG)


def selftest():
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    def history(method, seed):
        return np.array([(3 if method == "bp" else 30, 0.5, 0.9), (10 + seed, 0.3, 0.99)])

    def scripted(values, default=1.0):
        queue = list(values)
        return lambda: queue.pop(0) if queue else default

    def session(log, benchmark, stop_after=None, wrong=None):
        calls = []

        def timed(method, seed):
            if stop_after is not None and len(calls) == stop_after:
                raise KeyboardInterrupt
            calls.append((method, seed))
            offset = 1 if (method, seed) == wrong else 0
            return 0.001 * (seed + 1), history(method, seed) + offset

        collect(log, benchmark, timed, history, "made-up", say=lambda *_: None)
        return calls

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        log = folder / "clean.csv"
        calls = session(log, scripted([]))
        state, per_seed, summary = summarise(part_b.read_rows(log))
        check(len(state["complete"]) == 5 and state["met"], "steady benchmarks: exactly 5 rounds")
        check(calls[:2] == [("bp", 999), ("ea", 999)] and len(calls) == 2 + 5 * 60, "one warm-up per method")
        rounds = [calls[2 + 60 * i:62 + 60 * i] for i in range(5)]
        firsts = [[block[2 * s][0] for s in range(30)] for block in rounds]
        check(all(f.count("bp") == 15 for f in firsts) and all(a != b for a, b in zip(firsts[0], firsts[1]))
              and firsts[0][:3] == ["bp", "ea", "bp"] and firsts[0] == firsts[2],
              "the first method alternates by seed and flips every round")
        check(np.isclose(summary[0]["total_seconds"], 0.001 * 465) and np.isclose(summary[0]["median_seconds"], 0.0155)
              and summary[0]["total_cost"] == sum(range(10, 40)), "per-seed medians, rank median and totals")
        check(len(session(log, scripted([]))) == 0, "a finished log is not extended")
        describe(part_b.read_rows(log), state, summary)

        log = folder / "slow.csv"
        session(log, scripted([1.0, 1.0, 1.3, 1.0]))
        state = judge(part_b.read_rows(log))
        check(len(state["complete"]) == 6 and [a["number"] for a in state["chosen"]] == [1, 3, 4, 5, 6],
              "a round with one benchmark over 1.2 x best is repeated")

        log = folder / "faster.csv"
        session(log, scripted([1.3] * 6, default=1.0))
        state = judge(part_b.read_rows(log))
        check([a["number"] for a in state["chosen"]] == [4, 5, 6, 7, 8] and state["met"],
              "a later, faster benchmark rejects earlier rounds")

        log = folder / "never.csv"
        values = [v for i in range(10) for v in ((1.0, 1.0) if i < 2 else (1.5 + i / 10, 1.5))]
        session(log, scripted(values))
        rows = part_b.read_rows(log)
        state, _, summary = summarise(rows)
        check(len(state["complete"]) == 10 and not state["met"]
              and sorted(a["number"] for a in state["chosen"]) == [1, 2, 3, 4, 5]
              and not summary[0]["slow_round_condition_met"],
              "at most 5 extra rounds; then the 5 lowest benchmarks, flagged")
        check(any("WARNING" in line for line in describe(rows, state, summary)), "the report carries the warning")

        log = folder / "interrupted.csv"
        try:
            session(log, scripted([]), stop_after=2 + 60 + 25)
        except KeyboardInterrupt:
            pass
        with log.open("a", encoding="utf-8") as handle:
            handle.write("2026-01-01,1,2")
        calls = session(log, scripted([]))
        state = judge(part_b.read_rows(log))
        redone = [a for a in state["chosen"] if a["round"] == 2]
        check(not state["attempts"][2]["complete"] and state["attempts"][2]["closed"] and redone[0]["number"] == 3,
              "an interrupted round is logged as discarded and redone, even after a cut-off line")
        check(len(state["complete"]) == 5 and len(calls) == 2 + 4 * 60, "resume repeats the warm-ups, keeps round 1")
        check(calls[2:62] == rounds[1], "the redone round keeps its method order")

        log = folder / "mismatch.csv"
        for message in ("a history that differs stops the timing", "a logged mismatch blocks further timing"):
            try:
                session(log, scripted([]), wrong=("ea", 3))
            except SystemExit:
                check(any(r["event"] == "mismatch" for r in part_b.read_rows(log)), message)
            else:
                raise AssertionError(message)
    print("timing logic passed on made-up data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="run", choices=("run", "report", "selftest"))
    {"run": run, "report": report, "selftest": selftest}[parser.parse_args().command]()
