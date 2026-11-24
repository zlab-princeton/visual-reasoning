"""Resume-safe driver; successful completion requires every planned contrast."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from protocol import *


def validate(cfg, label):
    from PIL import Image

    spec = cfg["shards"][label]
    out = Path(cfg["out_root"]) / label
    samples = keyed(read(spec["samples"]))
    plans = keyed(read(out / "plans.jsonl"))
    crops = keyed(read(out / "crops.jsonl"))
    assert samples and set(samples) == set(plans) == set(crops), "Incomplete cohort"
    normals = keyed(read(out / "normal_images.jsonl"))
    preserved = keyed(read(out / "preserve_images.jsonl"))
    assert set(normals) == set(preserved) == set(samples), "Missing generation"
    for group, field in [(normals, "hint"), (preserved, "preserve_hint")]:
        for key, row in group.items():
            assert not row.get("error") and row["prompt"] == plans[key][field]
            with Image.open(row["output_image"]) as im:
                im.verify()
    answers = keyed(read(out / "answers.jsonl"), ("uid", "condition"))
    expected = {
        (key[0], c) for key in plans for c in CONDITIONS if c != "crop_zoom" or crops[key]["eligible"]
    }
    assert set(answers) == expected, "Answer coverage mismatch"
    for key, row in plans.items():
        uid = key[0]
        ref = answers[(uid, "hint_only")]["messages"]
        for c in ["generated", "duplicate_original"] + (["crop_zoom"] if crops[key]["eligible"] else []):
            msg = answers[(uid, c)]["messages"]
            assert msg[:2] == ref[:2] and msg[2]["content"][-1] == ref[2]["content"][-1]
        p0 = answers[(uid, "preserve_hint_only")]["messages"]
        p1 = answers[(uid, "preserve_generated")]["messages"]
        assert p0[:2] == p1[:2] and p0[2]["content"][-1] == p1[2]["content"][-1]
        if crops[key]["eligible"]:
            assert crop_candidate(row["hint"]) and crops[key]["hint"] == row["hint"]
            with Image.open(crops[key]["output_image"]) as im:
                im.verify()
    assert all(r["pred"].strip() and not r.get("error") for r in answers.values())
    result = {
        "status": "complete",
        "samples": len(samples),
        "answers": len(answers),
        "crop_eligible": sum(r["eligible"] for r in crops.values()),
        "answer_token_limit_hits": sum(r["usage"]["hit_token_limit"] for r in answers.values()),
    }
    (out / "validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result


def run(config, label):
    cfg = json.loads(Path(config).read_text())
    spec = cfg["shards"][label]
    out = Path(cfg["out_root"]) / label
    out.mkdir(parents=True, exist_ok=True)
    src = Path(cfg["engine_dir"]).resolve()
    manifest = {
        "config": cfg,
        "shard": label,
        "samples_sha256": sha(spec["samples"]),
        "reuse_sha256": sha(spec["reuse"]) if spec.get("reuse") else None,
        "code_sha256": {
            name: sha(Path(__file__).with_name(name)) for name in ["run.py", "vlm_stage.py", "protocol.py"]
        },
        "generator_code_sha256": sha(src / "batched_generation_flux.py"),
    }
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Changed protocol/cohort/code: use a new run directory")
    path.write_text(json.dumps(manifest, indent=2))
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            (str(src), str(Path(__file__).resolve().parents[2] / "src"), os.environ.get("PYTHONPATH", ""))
        ),
        "PYTHONUTF8": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }

    def stage(name):
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("vlm_stage.py")),
                "--config",
                config,
                "--shard",
                label,
                "--stage",
                name,
            ],
            env=env,
            check=True,
        )

    stage("plan")
    plans = read(out / "plans.jsonl")
    for variant, field in [("normal", "hint"), ("preserve", "preserve_hint")]:
        target = out / f"{variant}_images.jsonl"
        if target.exists():
            continue
        reused = []
        pending = []
        for row in plans:
            if variant == "normal" and row.get("reused_image"):
                reused.append(
                    {
                        "uid": row["uid"],
                        "sample_idx": 0,
                        "prompt": row[field],
                        "output_image": row["reused_image"],
                        "error": None,
                        "reused": True,
                    }
                )
            else:
                pending.append(
                    {
                        "uid": row["uid"],
                        "gen_hint": row[field],
                        "source_images": row["source_images"],
                        "benchmark": row["benchmark"],
                    }
                )
        if pending:
            inp = out / f"{variant}_inputs.jsonl"
            write(inp, pending)
            gen_out = out / f"{variant}_generation"
            command = [
                sys.executable,
                str(src / "batched_generation_flux.py"),
                "--model",
                cfg["generator"],
                "--input_jsonl",
                str(inp),
                "--out_dir",
                str(gen_out),
                "--num_samples",
                "1",
                "--skip_if_empty",
                "--resume",
                "--dtype",
                "bf16",
            ]
            for k, v in cfg["generation"].items():
                command += ["--" + k, str(v)]
            subprocess.run(command, env=env, check=True)
            generated = read(gen_out / "outputs.all.jsonl")
            assert set(keyed(generated)) == set(keyed(pending))
            assert all(r.get("output_image") and not r.get("error") for r in generated)
            reused += generated
        assert set(keyed(reused)) == set(keyed(plans))
        write(target, reused)
    stage("answer")
    validate(cfg, label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--shard", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        validate(json.loads(Path(args.config).read_text()), args.shard)
    else:
        run(args.config, args.shard)
