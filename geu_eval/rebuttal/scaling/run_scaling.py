"""Plan once, edit sequentially, and evaluate the originals plus the latest helper."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def index(rows, sample_idx=0):
    result = {}
    for row in rows:
        uid = row["uid"]
        if uid in result or row.get("sample_idx", sample_idx) != sample_idx:
            raise ValueError(f"Duplicate UID or multiple trajectories: {uid}")
        result[uid] = row
    return result


def check_image(path):
    from PIL import Image

    if not path:
        raise ValueError("Missing image path")
    with Image.open(path) as im:
        im.verify()


def generation_rows(path, planners, previous=None, complete=True):
    rows = index(read(path))
    if not set(rows) <= set(planners) or (complete and set(rows) != set(planners)):
        raise ValueError(f"Cohort mismatch: {path}")
    for uid, row in rows.items():
        if row.get("error"):
            raise ValueError(f"Failed generation {uid}: {row['error']}")
        hint = row.get("gen_hint", row.get("prompt"))
        if hint != planners[uid]["gen_hint"]:
            raise ValueError(f"Fixed hint mismatch: {uid}")
        check_image(row.get("output_image"))
        if previous is not None:
            source = row.get("source_image", row.get("gen_init_image"))
            if not source or Path(source).resolve() != Path(previous[uid]["output_image"]).resolve():
                raise ValueError(f"Not an edit of previous round: {uid}")
    return rows


def run(config, benchmark, preflight=False):
    cfg = json.loads(Path(config).read_text())
    spec = cfg["benchmarks"][benchmark]
    src = Path(cfg["engine_dir"]).resolve()
    root = Path(cfg["out_root"]).resolve() / benchmark
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            (str(src), str(Path(__file__).resolve().parents[2] / "src"), os.environ.get("PYTHONPATH", ""))
        ),
        "PYTHONUTF8": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if spec.get("samples_jsonl"):
        root.mkdir(parents=True, exist_ok=True)
        if preflight:
            rows = read(spec["samples_jsonl"])
            print(
                json.dumps(
                    {"benchmark": benchmark, "fresh_cohort": len(rows), "inputs": spec["samples_jsonl"]}
                )
            )
            return
        hint_dir = root / "hint"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("hint_once.py")),
                "--model",
                cfg["vlm"],
                "--input_jsonl",
                spec["samples_jsonl"],
                "--out_dir",
                str(hint_dir),
                "--batch_size",
                "1",
                "--max_tokens",
                "256",
                "--temperature",
                "0",
                "--max_images",
                str(cfg["answer"]["max_images"]),
                "--resume",
            ],
            env=env,
            check=True,
        )
        raw_plans = read(hint_dir / "outputs.all.jsonl")
        if set(index(raw_plans)) != set(index(read(spec["samples_jsonl"]))):
            raise ValueError("Planner cohort mismatch")
        if any(r.get("error") for r in raw_plans):
            raise ValueError("Planner failed; do not silently exclude samples")
        spec["planner_jsonl"] = str(root / "planner.jsonl")
        write(spec["planner_jsonl"], [{**r, "eval_prompt": r["question"]} for r in raw_plans])
    planners = index(read(spec["planner_jsonl"]))
    if not planners:
        raise ValueError("Empty cohort")
    for row in planners.values():
        if not row.get("gen_hint", "").strip() or not row.get("eval_prompt"):
            raise ValueError("Need original fixed gen_hint and exact eval_prompt for every UID")
        if not row.get("source_images"):
            raise ValueError("Missing original source images")
        for path in row["source_images"]:
            check_image(path)
    first = generation_rows(spec["round1_jsonl"], planners) if spec.get("round1_jsonl") else {}
    # A round-2 import must explicitly identify round 1 as its image source.
    second = (
        generation_rows(spec["round2_jsonl"], planners, first, complete=False)
        if spec.get("round2_jsonl")
        else {}
    )
    for key in ("vlm", "generator"):
        if not Path(cfg[key]).is_dir():
            raise ValueError(f"Missing local checkpoint: {cfg[key]}")
    if not (Path(cfg["vlm"]) / "config.json").exists():
        raise ValueError("Missing VLM config.json")
    if not (Path(cfg["generator"]) / "model_index.json").exists():
        raise ValueError("Missing FLUX model_index.json")
    targets = cfg["answer_rounds"]
    if not set([3, 4, 5, 8, 10]) <= set(targets):
        raise ValueError("Need answer checkpoints 3,4,5,8,10")
    provenance = {
        key: {"path": spec[key], "sha256": digest(spec[key])}
        for key in ("samples_jsonl", "planner_jsonl", "round1_jsonl", "round2_jsonl")
        if spec.get(key)
    }
    manifest = {
        "config": cfg,
        "benchmark": benchmark,
        "inputs": provenance,
        "cohort": len(planners),
        "reused_round1": len(first),
        "reused_round2": len(second),
        "protocol": "fixed hint; previous helper only as generation input; originals + latest helper for answering",
        "source_sha256": {
            n: digest(src / n) for n in ("batched_generation_flux.py", "local_stage3_ablation.py")
        },
        "driver_sha256": {
            n: digest(Path(__file__).with_name(n))
            for n in ("run_scaling.py", "hint_once.py", "answer_round.py")
        },
    }
    model_manifest = Path(__file__).with_name("model_manifest.json")
    if model_manifest.exists():
        manifest["model_revisions"] = json.loads(model_manifest.read_text())
    print(json.dumps(manifest, ensure_ascii=False), flush=True)
    if preflight:
        return manifest
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Configuration/provenance changed; use a new output directory")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    # Stage-3 helper consumes question as its exact evaluation prompt.
    plan_path = root / "planner_for_answers.jsonl"
    write(plan_path, [{**r, "question": r["eval_prompt"]} for r in planners.values()])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            (str(src), str(Path(__file__).resolve().parents[2] / "src"), os.environ.get("PYTHONPATH", ""))
        ),
        "PYTHONUTF8": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    previous = first or {uid: {"output_image": p["source_images"][0]} for uid, p in planners.items()}
    if not first:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("answer_round.py")),
                "--model",
                cfg["vlm"],
                "--planner_jsonl",
                str(plan_path),
                "--generation_jsonl",
                str(plan_path),
                "--out_dir",
                str(root / "baseline"),
                "--conditions",
                "base",
                "--batch_size",
                str(cfg["answer"]["batch_size"]),
                "--max_tokens",
                str(cfg["answer"]["max_tokens"]),
                "--max_images",
                str(cfg["answer"]["max_images"]),
                "--temperature",
                "0",
                "--resume",
            ],
            env=env,
            check=True,
        )
        baseline = index(read(root / "baseline" / "outputs.all.jsonl"), sample_idx=-1)
        if set(baseline) != set(planners) or any(r.get("error") for r in baseline.values()):
            raise ValueError("Incomplete/failed baseline")
    for number in range(2 if first else 1, max(targets) + 1):
        directory = root / f"round{number:02d}"
        path = directory / "generation.jsonl"
        if path.exists():
            current = generation_rows(path, planners, previous)
        else:
            current = dict(second) if number == 2 else {}
            pending = [uid for uid in planners if uid not in current]
            if pending:
                inputs = directory / "generation_inputs.jsonl"
                write(
                    inputs,
                    [
                        {
                            "uid": uid,
                            "gen_hint": planners[uid]["gen_hint"],
                            "source_images": [previous[uid]["output_image"]],
                            "benchmark": planners[uid]["benchmark"],
                        }
                        for uid in pending
                    ],
                )
                out = directory / "generated"
                gen = cfg["generation"]
                command = [
                    sys.executable,
                    str(src / "batched_generation_flux.py"),
                    "--model",
                    cfg["generator"],
                    "--input_jsonl",
                    str(inputs),
                    "--out_dir",
                    str(out),
                    "--num_samples",
                    "1",
                    "--skip_if_empty",
                    "--resume",
                    "--dtype",
                    "bf16",
                ]
                for name in (
                    "batch_size",
                    "size",
                    "steps",
                    "guidance",
                    "true_cfg_scale",
                    "seed_base",
                    "seed_mode",
                ):
                    command += ["--" + name, str(gen[name])]
                subprocess.run(command, env=env, check=True)
                generated = generation_rows(
                    out / "outputs.all.jsonl", {u: planners[u] for u in pending}, previous
                )
                current.update(generated)
            write(path, [current[uid] for uid in planners])
            current = generation_rows(path, planners, previous)
        if number in targets:
            output = directory / "answers"
            command = [
                sys.executable,
                str(Path(__file__).with_name("answer_round.py")),
                "--model",
                cfg["vlm"],
                "--planner_jsonl",
                str(plan_path),
                "--generation_jsonl",
                str(path),
                "--out_dir",
                str(output),
                "--conditions",
                "visual",
                "--num_visual_samples",
                "1",
                "--resume",
            ]
            for name in ("batch_size", "max_tokens", "temperature", "top_p", "max_images"):
                command += ["--" + name, str(cfg["answer"][name])]
            subprocess.run(command, env=env, check=True)
            answers = index(read(output / "outputs.all.jsonl"))
            if set(answers) != set(planners) or any(r.get("error") for r in answers.values()):
                raise ValueError(
                    f"Incomplete/failed answering at round {number}; do not score errors as wrong"
                )
        previous = current
        (root / "progress.json").write_text(
            json.dumps({"last_completed_round": number, "cohort": len(planners)})
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run(args.config, args.benchmark, args.preflight)
