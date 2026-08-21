import json
import os
import random
import shutil
from pathlib import Path

# ============ CONFIG ============
BASE_DIR = Path("runs_new/interleave/gemini_flash_nanabana")
OUTPUT_DIR = Path("failure_cases")
N_SAMPLES = 10
RANDOM_SEED = 42
# ================================

random.seed(RANDOM_SEED)

def load_jsonl(path):
    records = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"  [WARN] Failed to parse line: {e}")
    return records

def copy_image(src_path_str, dest_folder, prefix=""):
    if not src_path_str:
        return
    src = Path(src_path_str)
    if src.exists():
        dest_name = f"{prefix}{src.name}" if prefix else src.name
        shutil.copy(src, dest_folder / dest_name)
    else:
        print(f"    [WARN] Image not found: {src_path_str}")

def process_benchmark(benchmark_dir: Path):
    name = benchmark_dir.name

    # Find judged file
    judged_path = benchmark_dir / "outputs.judged.jsonl"
    if not judged_path.exists():
        judged_path = benchmark_dir / "judged.jsonl"
    if not judged_path.exists():
        print(f"  [SKIP] No judged file: {name}")
        return

    # Find outputs file
    outputs_path = benchmark_dir / "outputs.all.jsonl"
    if not outputs_path.exists():
        outputs_path = benchmark_dir / "outputs.jsonl"
    if not outputs_path.exists():
        print(f"  [SKIP] No outputs file: {name}")
        return

    judged = load_jsonl(judged_path)
    outputs = load_jsonl(outputs_path)

    # uid -> output record
    output_map = {r["uid"]: r for r in outputs if "uid" in r}

    # Filter failures only
    failures = [
        r for r in judged
        if r.get("judge", {}).get("correct", True) == False
    ]

    print(f"  {name}: {len(failures)} failures / {len(judged)} total")

    if not failures:
        print(f"  [SKIP] No failures")
        return

    sampled = random.sample(failures, min(N_SAMPLES, len(failures)))

    for record in sampled:
        uid = record["uid"]
        out_folder = OUTPUT_DIR / name / uid
        out_folder.mkdir(parents=True, exist_ok=True)

        # Merge output record into record for full info
        full = {**output_map.get(uid, {}), **record}

        # --- summary.txt (human readable) ---
        with open(out_folder / "summary.txt", "w") as f:
            f.write(f"UID: {uid}\n")
            f.write(f"Benchmark: {name}\n")
            f.write("=" * 60 + "\n\n")

            # Extract question from eval_prompt
            ep = full.get("eval_prompt", "")
            q_lines = [l for l in ep.splitlines() if l.startswith("Question:")]
            question = q_lines[0] if q_lines else ep
            f.write(f"QUESTION:\n{question}\n\n")

            f.write(f"GEN HINT:\n{full.get('gen_hint') or full.get('raw_planner_text', 'N/A')}\n\n")
            f.write(f"PREDICTION : {full.get('pred', 'N/A')}\n")
            f.write(f"ANSWER     : {full.get('answer', 'N/A')}\n\n")

            judge = full.get("judge", {})
            f.write(f"JUDGE METHOD   : {judge.get('method', 'N/A')}\n")
            f.write(f"JUDGE RATIONALE: {judge.get('rationale', 'N/A')}\n\n")

            error = full.get("error_analysis", {})
            if error:
                f.write(f"ERROR CATEGORY : {error.get('error_category', 'N/A')}\n")
                f.write(f"ERROR RATIONALE: {error.get('rationale', 'N/A')}\n\n")

            f.write(f"RAW MODEL OUTPUT:\n{full.get('raw_model_text', 'N/A')}\n")

        # --- info.json (full record) ---
        with open(out_folder / "info.json", "w") as f:
            json.dump(full, f, indent=2, ensure_ascii=False)

        # --- Copy images ---
        for i, img in enumerate(full.get("source_images", [])):
            copy_image(img, out_folder, prefix=f"input_{i:02d}__")

        copy_image(full.get("output_image", ""), out_folder, prefix="generated__")

    print(f"  -> Saved {len(sampled)} samples to {OUTPUT_DIR / name}/")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not BASE_DIR.exists():
        print(f"ERROR: BASE_DIR not found: {BASE_DIR}")
        print("Please update BASE_DIR to point to your data directory.")
        return

    benchmark_dirs = sorted([d for d in BASE_DIR.iterdir() if d.is_dir()])
    print(f"Found {len(benchmark_dirs)} benchmark directories under {BASE_DIR}\n")

    for bdir in benchmark_dirs:
        print(f"Processing: {bdir.name}")
        process_benchmark(bdir)

    print(f"\nDone! Results saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()