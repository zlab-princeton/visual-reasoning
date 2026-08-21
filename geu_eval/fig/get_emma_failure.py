

jsonl_path = "${RUNS_ROOT:-runs}/infer/interleave_v2/qwen3vl8b_sd35_firstimg/emma_math/outputs.all.jsonl"

#filter all that meta"category": "Multi-hop Visual Object Counting" and pred != answer 

import json
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm
out_path = Path(jsonl_path).parent / "emma_math_failure.jsonl"
failures = []
with open(jsonl_path, "r") as f:
    for line in tqdm(f):
        item = json.loads(line)
        if item["meta"]["category"] == "Multi-hop Visual Object Counting":
            pred = item["pred"].strip().lower()
            answer = item["answer"].strip().lower()
            if pred != answer:
                failures.append(item)
with open(out_path, "w") as f:
    for item in failures:
        f.write(json.dumps(item) + "\n")
print(f"Saved {len(failures)} failures to {out_path}")