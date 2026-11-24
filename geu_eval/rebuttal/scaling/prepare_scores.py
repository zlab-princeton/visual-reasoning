"""Assemble the baseline and checkpoint answers for the shared semantic scorer."""

import argparse
import json
from pathlib import Path

from run_scaling import index, read, write


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    cfg = json.loads(args.config.read_text())
    seen = set()
    for label, spec in cfg["benchmarks"].items():
        run = Path(cfg["out_root"]) / label
        cohort = index(read(spec["samples_jsonl"]))
        if seen & cohort.keys():
            raise ValueError(f"Overlapping cohorts in {label}")
        seen.update(cohort)
        output = []
        for number in [0, *cfg["answer_rounds"]]:
            condition = f"round{number:02d}" if number else "baseline"
            path = run / (f"{condition}/answers" if number else "baseline") / "outputs.all.jsonl"
            rows = read(path)
            if index(rows, 0 if number else -1).keys() != cohort.keys():
                raise ValueError(f"Missing answers in {path}")
            for row in rows:
                if (
                    row.get("error")
                    or not row["pred"].strip()
                    or row["condition"] != ("visual" if number else "base")
                ):
                    raise ValueError(f"Invalid answer for {row['uid']} in {path}")
                output.append(
                    {
                        **row,
                        "source_condition": row["condition"],
                        "round": number,
                        "source_file": str(path),
                        "condition": condition,
                    }
                )
        write(args.out / label / "answers.jsonl", output)


if __name__ == "__main__":
    main()
