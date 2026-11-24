import os, json, concurrent.futures, urllib.request
from pathlib import Path
from huggingface_hub import hf_hub_download

ROOT = Path(os.environ["JANUS_RUN_ROOT"]).expanduser().resolve()
raw = ROOT / "data_remaining" / "raw"
raw.mkdir(parents=True, exist_ok=True)
revisions = json.loads(Path(__file__).with_name("dataset_revisions.json").read_text())
specs = {
    "ChartQAPro": ("ahmed-masry/ChartQAPro", ["data/test-00000-of-00001.parquet"]),
    "VisualLogic": ("VisuLogic/VisuLogic", ["data.jsonl", "images.zip"]),
    "VisualPuzzles": ("neulab/VisualPuzzles", ["data/train-00000-of-00001.parquet"]),
    "Rover": (
        "cheryyunl/ROVER",
        ["ROVER-TG/train-00000-of-00002.parquet", "ROVER-TG/train-00001-of-00002.parquet"],
    ),
    "SAT": ("array/SAT", ["SAT_test.parquet"]),
    "RoboSpatial_configuration": (
        "chanhee-luke/RoboSpatial-Home",
        ["data/configuration-00000-of-00001.parquet"],
    ),
}


def download(item):
    name, (repo, files) = item
    rev = revisions[name]
    paths = [hf_hub_download(repo, f, repo_type="dataset", revision=rev) for f in files]
    result = {"repo": repo, "revision": rev, "files": dict(zip(files, paths))}
    (raw / (name + ".json")).write_text(json.dumps(result, indent=2))
    print("READY", name, flush=True)
    return name, result


with concurrent.futures.ThreadPoolExecutor(6) as ex:
    results = dict(ex.map(download, specs.items()))
# Official ERQA TFRecord, pinned to its repository revision.
rev = revisions["ERQA"]
p = raw / "erqa.tfrecord"
url = f"https://raw.githubusercontent.com/embodiedreasoning/ERQA/{rev}/data/erqa.tfrecord"
if not p.exists():
    with urllib.request.urlopen(url) as response, open(str(p) + ".tmp", "wb") as target:
        import shutil

        shutil.copyfileobj(response, target, 8 * 1024 * 1024)
    Path(str(p) + ".tmp").replace(p)
results["ERQA"] = {"repo": "embodiedreasoning/ERQA", "revision": rev, "files": {"erqa.tfrecord": str(p)}}
(raw / "ERQA.json").write_text(json.dumps(results["ERQA"], indent=2))
(raw / "sources.json").write_text(json.dumps(results, indent=2))
print("ALL DOWNLOADS READY", flush=True)
