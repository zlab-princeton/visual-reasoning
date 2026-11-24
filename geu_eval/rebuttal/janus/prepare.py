import argparse, os, sys, json, hashlib
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import snapshot_download

ROOT = Path(os.environ["JANUS_RUN_ROOT"]).expanduser().resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "preprocess"))
(ROOT / "data").mkdir(parents=True, exist_ok=True)
from process_to_jsonl import parse_mathvista, parse_robospatial, parse_vstar, to_pil, resize_max_side


def dump(name, rows):
    p = ROOT / "data" / f"{name}.jsonl"
    assert len({r["uid"] for r in rows}) == len(rows)
    for r in rows:
        assert r["source_images"] and all(Path(x).exists() for x in r["source_images"])
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(name, len(rows), flush=True)
    return {"count": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


manifest = {}
rows = []
cli = argparse.ArgumentParser(description="Prepare the first three Janus benchmarks and checkpoint.")
vstar = cli.add_mutually_exclusive_group()
vstar.add_argument("--vstar-raw", type=Path, help="Local checkout of craigwu/vstar_bench")
vstar.add_argument(
    "--vstar-jsonl", nargs="+", type=Path, help="Processed V*Bench JSONL(s) covering all 191 questions."
)
cli.add_argument("--model-path", type=Path, help="Use an existing Janus-Pro-7B checkpoint.")
cli.add_argument(
    "--data-only", action="store_true", help="Prepare benchmarks without downloading Janus weights."
)
args = cli.parse_args()
revisions = json.loads(Path(__file__).with_name("dataset_revisions.json").read_text())
if not args.vstar_jsonl:
    raw = args.vstar_raw or Path(
        snapshot_download(
            "craigwu/vstar_bench",
            repo_type="dataset",
            revision=revisions["VSTAR"],
            allow_patterns=["test_questions.jsonl", "relative_position/*", "direct_attributes/*"],
        )
    )
    folder = ROOT / "data/VSTAR/images"
    folder.mkdir(parents=True, exist_ok=True)
    for line in (raw / "test_questions.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        source = json.loads(line)
        row = parse_vstar(source, split="test", benchmark="VSTAR")
        target = folder / (row["uid"] + ".png")
        if not target.exists():
            resize_max_side(to_pil(str(raw / source["image"])), 1024).save(target)
        rows.append(
            {k: row[k] for k in ("uid", "question", "answer")}
            | {
                "benchmark": "VSTAR",
                "split": "test",
                "source_images": [str(target)],
                "meta": json.loads(row["meta_json"]),
            }
        )
for path in args.vstar_jsonl or []:
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["source_images"] = [
            str((path.resolve().parent / image).resolve()) for image in row["source_images"]
        ]
        rows.append(row)
assert len(rows) == 191
manifest["VSTAR"] = dump("VSTAR", rows)
for name, repo, split, parser, imagecol in [
    ("MathVista", "AI4Math/MathVista", "testmini", parse_mathvista, "decoded_image"),
    ("RoboSpatial", "chanhee-luke/RoboSpatial-Home", "compatibility", parse_robospatial, "img"),
]:
    revision = revisions[name]
    ds = load_dataset(repo, revision=revision, split=split)
    rows = []
    folder = ROOT / "data" / name / "images"
    folder.mkdir(parents=True, exist_ok=True)
    for row_index, row in enumerate(ds):
        item = parser(row, split=split, benchmark=name)
        assert item["keep"]
        if name == "RoboSpatial":
            item["uid"] = hashlib.sha256(
                json.dumps([repo, split, row_index, item["question"]]).encode()
            ).hexdigest()[:16]
        p = folder / (item["uid"] + ".png")
        if not p.exists():
            row[imagecol].convert("RGB").save(p)
        rows.append(
            {k: item[k] for k in ["uid", "question", "answer"]}
            | {
                "benchmark": name,
                "split": split,
                "source_images": [str(p)],
                "meta": json.loads(item["meta_json"]),
            }
        )
    assert len(rows) == (1000 if name == "MathVista" else 105)
    manifest[name] = dump(name, rows)
(ROOT / "data/manifest.json").write_text(json.dumps(manifest, indent=2))
if args.data_only:
    raise SystemExit(0)
print("Preparing checkpoint", flush=True)
path = (
    str(args.model_path.resolve())
    if args.model_path
    else snapshot_download(
        "deepseek-ai/Janus-Pro-7B",
        revision="5c3eb3fb2a3b61094328465ba61fcd4272090d67",
        allow_patterns=["*.json", "*.safetensors", "*.bin", "*.model", "*.txt"],
    )
)
(ROOT / "model_path.txt").write_text(path)
print("READY", path, flush=True)
