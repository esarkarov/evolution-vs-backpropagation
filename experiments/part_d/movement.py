from experiments import common

import argparse

import numpy as np

from experiments.part_b import run as part_b
from experiments.part_d import run as part_d

GROUPS = ("Wih", "bh", "Who", "bo")
SLICES = dict(Wih=slice(0, 8), bh=slice(8, 12), Who=slice(12, 20), bo=slice(20, 22))
EA_POPULATION = 30
EA_INIT_SCALE = 1.0
MOVEMENT = common.RESULTS / "part_d" / "part_d_movement.csv"
SUMMARY = common.RESULTS / "part_d" / "part_d_movement_summary.csv"


def load_weights(config, seed, folder):
    with np.load(part_d.run_path(folder, config, seed)) as data:
        if part_d.CONFIGS[config]["method"] == "bp":
            return {k: data[k] for k in GROUPS}
        return dict(genome=data["genome"])


def initial_population(seed):
    return np.random.default_rng(seed).normal(0, EA_INIT_SCALE, (EA_POPULATION, part_d.INDIVIDUAL_SIZE))


def movement_rows(config, seed, weights, module):
    if part_d.CONFIGS[config]["method"] == "bp":
        start, kept = module.init_params(np.random.default_rng(seed)), weights
        reference = "initial network"
    else:
        population = initial_population(seed)
        nearest = int(np.argmin(np.linalg.norm(population - weights["genome"], axis=1)))
        start = {k: population[nearest][s] for k, s in SLICES.items()}
        kept = {k: weights["genome"][s] for k, s in SLICES.items()}
        reference = f"nearest initial member (proxy, member {nearest})"
    rows = []
    for group in GROUPS:
        difference = np.asarray(kept[group], float) - np.asarray(start[group], float)
        rows.append(dict(config=config, seed=seed, group=group, reference=reference,
                         l2=float(np.linalg.norm(difference)), max_abs=float(np.abs(difference).max()),
                         unchanged=int(np.array_equal(kept[group], start[group])),
                         kept_rms=float(np.sqrt(np.mean(np.asarray(kept[group], float) ** 2)))))
    return rows


def summarise(rows):
    summary = []
    for config in part_d.REPORTED:
        for group in GROUPS:
            chosen = [r for r in rows if r["config"] == config and r["group"] == group]
            if not chosen:
                continue
            l2 = np.array([r["l2"] for r in chosen])
            summary.append(dict(config=config, group=group, runs=len(chosen),
                                seeds_changed=int(sum(r["unchanged"] == 0 for r in chosen)),
                                seeds_exactly_unchanged=int(sum(r["unchanged"] for r in chosen)),
                                median_l2=float(np.median(l2)), min_l2=float(l2.min()), max_l2=float(l2.max()),
                                median_max_abs=float(np.median([r["max_abs"] for r in chosen])),
                                reference=chosen[0]["reference"]))
    return summary


def collect(modules, configs, seeds, folder):
    rows = []
    for config in configs:
        spec = part_d.CONFIGS[config]
        module = modules["ea"] if spec["method"] == "ea" else modules[spec["module"]]
        for seed in seeds:
            rows += movement_rows(config, seed, load_weights(config, seed, folder), module)
    return rows


def report():
    common.refuse_existing(MOVEMENT, SUMMARY)
    part_d.guard()
    modules = part_d.load_part_d()
    rows = collect(modules, part_d.REPORTED, part_d.OFFICIAL_SEEDS, part_d.SOURCE_RUNS)
    summary = summarise(rows)
    part_b.write_table(MOVEMENT, rows)
    part_b.write_table(SUMMARY, summary)
    print(f"movement of {len(rows)} run-groups written; seeds 0-19")


def selftest():
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print(f"  ok  {message}")

    modules = part_d.load_part_d()
    mlp = modules["step"]
    start = mlp.init_params(np.random.default_rng(5))
    moved = {k: v.copy() for k, v in start.items()}
    moved["Who"] = moved["Who"] + 0.5
    rows = {r["group"]: r for r in movement_rows("bp_step", 5, moved, mlp)}
    check(rows["Wih"]["unchanged"] == 1 and rows["bh"]["unchanged"] == 1 and rows["Wih"]["l2"] == 0.0,
          "equal groups are flagged unchanged with distance 0")
    check(rows["Who"]["unchanged"] == 0 and abs(rows["Who"]["l2"] - 0.5 * np.sqrt(8)) < 1e-12
          and abs(rows["Who"]["max_abs"] - 0.5) < 1e-12, "a shifted group has the right distance and maximum")
    population = initial_population(3)
    check(population.shape == (30, 22) and np.array_equal(population, initial_population(3)), "the initial population is rebuilt exactly")
    genome = population[7].copy()
    genome[SLICES["bo"]] += 2.0
    ea_rows = {r["group"]: r for r in movement_rows("ea_step", 3, dict(genome=genome), modules["ea"])}
    check(abs(ea_rows["bo"]["l2"] - 2.0 * np.sqrt(2)) < 1e-12 and ea_rows["Wih"]["unchanged"] == 1
          and "member 7" in ea_rows["Wih"]["reference"], "the nearest initial member is found and the proxy is labelled")
    first = np.random.default_rng(3).normal(0, 1, (30, 22))
    check(np.array_equal(first, population), "the start uses the first draw of default_rng(seed)")
    summary = summarise(movement_rows("bp_step", 5, moved, mlp))
    check({s["group"]: s["seeds_changed"] for s in summary} == dict(Wih=0, bh=0, Who=1, bo=0),
          "the summary counts seeds changed per group")
    print("part D movement logic passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="report", choices=("report", "selftest"))
    {"report": report, "selftest": selftest}[parser.parse_args().command]()
