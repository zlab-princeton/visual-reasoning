"""Make full-cohort shard configs from the prepared benchmark JSONLs."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COHORTS = {
    "chartqapro": ("data_remaining/ChartQAPro.jsonl", 1425),
    "erqa": ("data_remaining/ERQA.jsonl", 400),
    "mathvista": ("data/MathVista.jsonl", 1000),
    "vstar": ("data/VSTAR.jsonl", 191),
    "robospatial_compatibility": ("data/RoboSpatial.jsonl", 105),
}
SHARDS = {
    "scaling": {"chartqapro": 4, "erqa": 1, "mathvista": 3},
    "matched": {"vstar": 1, "robospatial_compatibility": 1, "chartqapro": 4},
}


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def index(rows):
    result = {row["uid"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate sample UID")
    return result


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def chart_cache(root):
    cache = {}
    for shard in sorted(root.glob("chartqapro_s*")):
        plan_path = shard / "planner.jsonl"
        gen_path = shard / "round01/generation.jsonl"
        plans = index(records(plan_path))
        images = index(records(gen_path))
        if plans.keys() != images.keys() or cache.keys() & plans.keys():
            raise ValueError(f"ChartQAPro cache coverage mismatch in {shard}")
        provenance = {
            name + "_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in (("planner", plan_path), ("generation", gen_path))
        }
        for uid, plan in plans.items():
            image = images[uid]
            if (
                image.get("error")
                or image["prompt"] != plan["gen_hint"]
                or not Path(image["output_image"]).is_file()
            ):
                raise ValueError(f"Incomplete cached helper for {uid}")
            cache[uid] = {
                "uid": uid,
                "hint": plan["gen_hint"],
                "eval_prompt": plan["eval_prompt"],
                "source_images": plan["source_images"],
                "output_image": image["output_image"],
                "provenance": provenance,
            }
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=SHARDS)
    for name in ("data-root", "work-dir", "vlm", "generator"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--reuse-chart-from", type=Path, help="Completed scaling run directory containing chartqapro_s*"
    )
    args = parser.parse_args()
    if args.reuse_chart_from and args.experiment != "matched":
        parser.error("--reuse-chart-from applies to matched controls")
    work = args.work_dir.resolve()
    data = work / "shards"
    data.mkdir(parents=True, exist_ok=True)
    settings = json.loads((HERE / "scaling/settings.json").read_text())
    config = {
        "engine_dir": str(HERE / "engines"),
        "out_root": str(work / "runs"),
        "vlm": str(args.vlm.resolve()),
        "generator": str(args.generator.resolve()),
        "generation": settings["generation"],
    }
    scaling = args.experiment == "scaling"
    if scaling:
        config.update(answer_rounds=settings["answer_rounds"], answer=settings["answer"])
    config["benchmarks" if scaling else "shards"] = shards = {}
    cache = chart_cache(args.reuse_chart_from.resolve()) if args.reuse_chart_from else None
    for name, count in SHARDS[args.experiment].items():
        source, expected = COHORTS[name]
        rows = records(args.data_root / source)
        keys = index(rows)
        if len(keys) != expected:
            raise ValueError(f"{source}: expected {expected} unique questions, got {len(keys)}")
        if name == "chartqapro" and cache is not None and keys.keys() != cache.keys():
            raise ValueError("Cached ChartQAPro run and input cohort do not match")
        for i in range(count):
            label = f"{name}_s{i}"
            part = rows[i::count]
            path = data / f"{label}.jsonl"
            write_jsonl(path, part)
            if scaling:
                shards[label] = {"samples_jsonl": str(path)}
            else:
                shards[label] = {"samples": str(path), "benchmark": name}
                if name == "chartqapro" and cache is not None:
                    reuse = data / f"{label}.reuse.jsonl"
                    write_jsonl(reuse, [cache[row["uid"]] for row in part])
                    shards[label]["reuse"] = str(reuse)
    (work / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (work / "shards.txt").write_text("\n".join(shards) + "\n")
    print(work / "config.json")


if __name__ == "__main__":
    main()
