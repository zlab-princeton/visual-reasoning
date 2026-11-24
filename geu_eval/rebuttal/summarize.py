"""Recompute the reported accuracies, crop subsets, and paired error transitions offline."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "matched"))
from score import paired_report


def load_outcomes(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    seen = set()
    for row in rows:
        key = (row["uid"], row["condition"])
        if key in seen or row["correct"] not in ("0", "1"):
            raise ValueError(f"Invalid or duplicate score {key} in {path}")
        seen.add(key)
        row["correct"] = row["correct"] == "1"
        groups.setdefault(row["benchmark"], {}).setdefault(row["condition"], {})[row["uid"]] = row["correct"]
    return rows, groups


def accuracy(values):
    return 100 * sum(values.values()) / len(values)


def transitions(before, after):
    if before.keys() != after.keys():
        raise ValueError("Paired conditions must contain the same questions")
    return {
        "introduced": sum(before[u] and not after[u] for u in before),
        "corrected": sum(not before[u] and after[u] for u in before),
    }


def summarize(directory):
    _, groups = load_outcomes(directory / "janus.csv.gz")
    janus = {}
    for name, cond in groups.items():
        before, after = cond["baseline"], cond["augmented"]
        janus[name] = {
            "n": len(before),
            "baseline": accuracy(before),
            "generated": accuracy(after),
            **transitions(before, after),
        }
    _, groups = load_outcomes(directory / "scaling.csv.gz")
    scaling = {}
    for name, cond in groups.items():
        expected = cond["baseline"].keys()
        checkpoints = [
            "baseline",
            "round01",
            "round02",
            "round03",
            "round04",
            "round05",
            "round08",
            "round10",
        ]
        if set(cond) != set(checkpoints) or any(cond[c].keys() != expected for c in checkpoints):
            raise ValueError(f"Incomplete scaling trajectory for {name}")
        scaling[name] = {"n": len(expected), "accuracy": {c: accuracy(cond[c]) for c in checkpoints}}
    rows, groups = load_outcomes(directory / "matched.csv.gz")
    scores = {(r["uid"], r["condition"]): r for r in rows}
    matched = paired_report(rows, scores)
    for name, cond in groups.items():
        eligible = cond["crop_zoom"].keys()
        matched[name]["crop_subset"] = {
            "n": len(eligible),
            **{
                c: accuracy({u: cond[c][u] for u in eligible})
                for c in ("hint_only", "crop_zoom", "generated")
            },
        }
    return {"janus": janus, "scaling": scaling, "matched": matched}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(summarize(args.scores), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
