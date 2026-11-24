"""Combine conservative rules and valid Gemini decisions; never hide unresolved rows."""

import argparse, json, collections
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("directory", type=Path)
a = p.parse_args()
root = a.directory
rows = [json.loads(x) for x in (root / "rules.jsonl").read_text(encoding="utf-8").splitlines()]
key = lambda r: (r["uid"], r["condition"])
assert len({key(r) for r in rows}) == len(rows)
judged = {}
if (root / "semantic.jsonl").exists():
    for line in (root / "semantic.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        assert type(r["correct"]) is bool
        assert key(r) not in judged, "Duplicate semantic decision"
        judged[key(r)] = r
unresolved_keys = {key(r) for r in rows if r["correct"] is None}
assert set(judged) <= unresolved_keys
combined = [judged.get(key(r), r) if r["correct"] is None else r for r in rows]
groups = collections.defaultdict(dict)
for r in combined:
    groups[r["benchmark"]].setdefault(r["uid"], {})[r["condition"]] = r["correct"]
expected = {
    "VSTAR": 191,
    "RoboSpatial": 105,
    "MathVista": 1000,
    "ChartQAPro": 1425,
    "VisualLogic": 1000,
    "VisualPuzzles": 1168,
    "Rover": 344,
    "SAT": 150,
    "ERQA": 400,
    "RoboSpatial_configuration": 123,
}
complete_cohort = {k: len(v) for k, v in groups.items()} == expected
report = {}
all_pending = 0
for name, rr in groups.items():
    assert all(set(v) == {"baseline", "augmented"} for v in rr.values())
    n = len(rr)
    pending = sum(x is None for v in rr.values() for x in v.values())
    all_pending += pending
    b = sum(v["baseline"] is True for v in rr.values())
    g = sum(v["augmented"] is True for v in rr.values())
    report[name] = {
        "n": n,
        "unresolved_responses": pending,
        "baseline_confirmed_correct": b,
        "augmented_confirmed_correct": g,
        "baseline_accuracy_pct": 100 * b / n if pending == 0 else None,
        "augmented_accuracy_pct": 100 * g / n if pending == 0 else None,
        "delta_percentage_points": 100 * (g - b) / n if pending == 0 else None,
        "improved_pairs": sum(v["baseline"] is False and v["augmented"] is True for v in rr.values()),
        "regressed_pairs": sum(v["baseline"] is True and v["augmented"] is False for v in rr.values()),
    }
result = {
    "status": "complete" if complete_cohort and not all_pending else "incomplete",
    "paired_samples": sum(len(v) for v in groups.values()),
    "unresolved_responses": all_pending,
    "benchmarks": report,
}
(root / "paired_accuracy.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
if result["status"] != "complete":
    raise SystemExit("The full ten-task paired evaluation is incomplete")
