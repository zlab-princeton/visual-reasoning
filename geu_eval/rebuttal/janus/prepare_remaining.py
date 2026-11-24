import os, sys, json, hashlib, zipfile, collections, concurrent.futures
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(os.environ["JANUS_RUN_ROOT"]).expanduser().resolve()
DATA = ROOT / "data_remaining"
RAW = DATA / "raw"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "preprocess"))
from process_to_jsonl import ADAPTERS, to_pil

NAMES = ["ChartQAPro", "VisualLogic", "VisualPuzzles", "Rover", "SAT", "ERQA", "RoboSpatial_configuration"]


def prepare(name):
    source = json.loads((RAW / (name + ".json")).read_text())
    files = source["files"]
    folder = DATA / name / "images"
    folder.mkdir(parents=True, exist_ok=True)
    skipped = collections.Counter()
    rows = []
    image_counts = collections.Counter()

    def emit(i, q, a, images, meta, split):
        uid = hashlib.sha256(
            json.dumps([source["repo"], source["revision"], name, split, i], ensure_ascii=False).encode()
        ).hexdigest()[:16]
        paths = []
        for j, im in enumerate(images):
            p = folder / (uid + f"_{j}.png")
            if not p.exists():
                to_pil(im).save(p)
            paths.append(str(p))
        assert paths and q.strip(), (name, i, "Missing image or question")
        image_counts[len(paths)] += 1
        rows.append(
            {
                "uid": uid,
                "benchmark": name,
                "split": split,
                "question": q,
                "answer": a,
                "source_images": paths,
                "meta": meta | {"source_row": i, "source_revision": source["revision"]},
            }
        )

    if name == "ERQA":
        from tfrecord.reader import tfrecord_iterator
        from tfrecord.example_pb2 import Example

        for i, blob in enumerate(tfrecord_iterator(files["erqa.tfrecord"])):
            ex = Example()
            ex.ParseFromString(bytes(blob))
            f = ex.features.feature
            emit(
                i,
                f["question"].bytes_list.value[0].decode(),
                f["answer"].bytes_list.value[0].decode(),
                list(f["image/encoded"].bytes_list.value),
                {
                    "visual_indices": list(f["visual_indices"].int64_list.value),
                    "question_type": [x.decode() for x in f["question_type"].bytes_list.value],
                },
                "test",
            )
        source_count = i + 1
    else:
        if name == "VisualLogic":
            unpack = RAW / "VisuLogic"
            unpack.mkdir(exist_ok=True)
            with zipfile.ZipFile(files["images.zip"]) as z:
                for member in z.infolist():
                    dest = (unpack / member.filename).resolve()
                    assert dest.is_relative_to(unpack.resolve())
                    if not dest.exists():
                        z.extract(member, unpack)
            iterator = (json.loads(x) for x in Path(files["data.jsonl"]).read_text().splitlines())
        else:

            def parquet_rows():
                for file in files.values():
                    for batch in pq.ParquetFile(file).iter_batches(batch_size=16):
                        yield from batch.to_pylist()

            iterator = parquet_rows()
        for i, r in enumerate(iterator):
            if name == "ChartQAPro" and str(r.get("Paragraph") or "").strip():
                skipped["paragraph_context"] += 1
                continue
            if name == "Rover" and r.get("problem_type") == "embodied":
                skipped["embodied_spatial_context"] += 1
                continue
            split = {
                "VisualPuzzles": "train",
                "Rover": "train",
                "SAT": "SAT_test",
                "RoboSpatial_configuration": "configuration",
            }.get(name, "test")
            item = ADAPTERS[name](r, split=split, benchmark=name)
            if not item["keep"]:
                assert name == "ChartQAPro" and r["Question Type"] == "Conversational", (name, i, item)
                skipped["conversational_adapter_exclusion"] += 1
                continue
            if name == "VisualLogic":
                images = [str(unpack / r["image_path"])]
            elif name == "Rover":
                images = [r[k] for k in ["image", "image2"] if r.get(k) is not None]
            elif name == "SAT":
                images = r["image_bytes"]
            elif name == "RoboSpatial_configuration":
                images = [r["img"]]
            else:
                images = [r["image"]]
            meta = json.loads(item["meta_json"])
            if name == "SAT":
                meta["correct_answer_raw"] = r["correct_answer"]
            answer = r["correct_answer"] if name == "SAT" else item["answer"]
            emit(i, item["question"], answer, images, meta, split)
        source_count = i + 1
    assert len({r["uid"] for r in rows}) == len(rows)
    p = DATA / (name + ".jsonl")
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(p)
    result = {
        "count": len(rows),
        "source_count": source_count,
        "excluded": dict(skipped),
        "image_counts": dict(image_counts),
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "source": source,
    }
    (DATA / (name + ".manifest.json")).write_text(json.dumps(result, indent=2))
    print("READY", name, json.dumps({k: v for k, v in result.items() if k != "source"}), flush=True)
    return name, result


targets = sys.argv[1:] or NAMES
assert set(targets) <= set(NAMES)
with concurrent.futures.ThreadPoolExecutor(4) as ex:
    dict(ex.map(prepare, targets))
manifest = {name: json.loads((DATA / (name + ".manifest.json")).read_text()) for name in NAMES}
assert set(manifest) == set(NAMES)
(DATA / "manifest.json").write_text(json.dumps(manifest, indent=2))
print("ALL PREPARED", sum(v["count"] for v in manifest.values()), flush=True)
