import csv
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "moons_splits.npz"


def path(relative):
    return ROOT / relative


def read_csv(relative):
    with path(relative).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_kv(relative):
    return {row["key"]: row["value"] for row in read_csv(relative)}


def methods_table():
    lines = path("docs/reference/methods.md").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("|"))
    end = start
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    rows = [[cell.strip().replace("`", "") for cell in line.strip().strip("|").split("|")] for line in lines[start:end]]
    header, body = rows[0], rows[2:]
    notes = [line for line in lines[end:] if line.startswith(("Both stop", "**Cost**"))]
    return header, body, notes


def points():
    data = np.load(SPLITS)
    return {name: data[name] for name in ("X_train", "y_train", "X_valid", "y_valid")}


def number(text, digits=3):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return text
    if value != 0 and abs(value) < 1e-3:
        return f"{value:.1e}"
    return f"{value:.{digits}f}"


def cost(text):
    if text in (None, ""):
        return "not defined"
    try:
        value = float(text)
    except ValueError:
        return text
    return f"{value:,.1f}"


def amount(text):
    value = float(text)
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.1f}"


def interval(low, high, style=cost):
    return f"{style(low)} to {style(high)}"


def success(successes, runs, low=None, high=None):
    share = f"{successes}/{runs}"
    if low is None or high is None:
        return share
    return f"{share} ({float(low) * 100:.0f} to {float(high) * 100:.0f}%)"


def seed_limits(text):
    low, high = text.split("-")
    return int(low), int(high)


def find(rows, **conditions):
    for row in rows:
        if all(row[key] == str(value) for key, value in conditions.items()):
            return row
    raise KeyError(conditions)


def report_lines(relative):
    return path(relative).read_text(encoding="utf-8").splitlines()


def history(relative):
    return np.load(path(relative))["history"]


def output_layer_check(lines):
    line = next(line for line in lines if line.startswith("Output layer"))
    found = re.search(r"\(step [^)]*\): (\d[\d.]*e[+-]\d+)", line)
    if not found:
        raise ValueError("no output-layer difference in the checks file")
    return found.group(1)
