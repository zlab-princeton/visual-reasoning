"""Local scoring via paper Flash-Lite judge; API failures stay unresolved.

Read one answers.jsonl per shard and retain unresolved API responses for retry.
"""

import argparse
import concurrent.futures
import json
import os
import sys
import random
import re
from pathlib import Path
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from judge_connection import auth_headers
from protocol import read, keyed, append, sha


def norm(value):
    return re.sub(r"\s+", " ", str(value).strip()).strip(" .").casefold()


def options(row):
    cs = row.get("meta", {}).get("choices") or row.get("meta", {}).get("options")
    if isinstance(cs, list):
        return [str(x) for x in cs]
    matches = re.findall(r"^\(?([A-H])\)\s+(.+)$", row["question"], re.M)
    if matches and [x[0] for x in matches] == [chr(65 + i) for i in range(len(matches))]:
        return [x[1] for x in matches]
    return []


def rule(row):
    pred = row["pred"].strip()
    # Only short direct responses qualify; ambiguous/multi-line output goes to the semantic judge.
    if not pred or "\n" in pred or len(pred) > 100:
        return None
    p, a = norm(pred), norm(row["answer"])
    if p == a:
        return True
    cs = options(row)
    if cs:

        def idx(text):
            s = norm(text)
            if re.fullmatch(r"\(?[a-h]\)?", s):
                n = ord(s.strip("()")) - 97
                return n if n < len(cs) else None
            found = [i for i, c in enumerate(cs) if norm(c) == s]
            return found[0] if len(found) == 1 else None

        x, y = idx(pred), idx(row["answer"])
        if x is not None and y is not None:
            return x == y
    if any(p in pair and a in pair for pair in [("yes", "no"), ("true", "false")]):
        return p == a
    return None


def paired_report(rows, scores):
    groups = {}
    for row in rows:
        k = (row["uid"], row["condition"])
        groups.setdefault(row["benchmark"], {}).setdefault(row["condition"], {})[row["uid"]] = scores.get(
            k, {}
        ).get("correct")
    report = {}
    contrasts = [
        ("baseline", "hint_only"),
        ("hint_only", "generated"),
        ("duplicate_original", "generated"),
        ("crop_zoom", "generated"),
        ("conditional_crop_policy", "generated"),
        ("generated", "preserve_generated"),
        ("hint_only", "preserve_hint_only"),
        ("preserve_hint_only", "preserve_generated"),
    ]
    rng = random.Random(20261112)
    for benchmark, conditions in groups.items():
        if "hint_only" in conditions:
            # Full-benchmark policy: perform real crop only on eligible hints; otherwise supply no helper.
            crops = conditions.get("crop_zoom", {})
            conditions["conditional_crop_policy"] = {
                u: crops.get(u, value) for u, value in conditions["hint_only"].items()
            }
        result = {
            "conditions": {},
            "contrasts": {},
            "conditional_crop_policy": "crop_zoom for eligible hints; hint_only otherwise; derived without additional inference",
        }
        for condition, values in conditions.items():
            unresolved = sum(v is None for v in values.values())
            result["conditions"][condition] = {
                "n": len(values),
                "unresolved": unresolved,
                "accuracy_pct": None if unresolved else 100 * sum(values.values()) / len(values),
            }
        for before, after in contrasts:
            if before not in conditions or after not in conditions:
                continue
            a, b = conditions[before], conditions[after]
            ids = sorted(set(a) & set(b))
            if before != "crop_zoom":
                assert set(a) == set(b)
            if any(a[u] is None or b[u] is None for u in ids):
                result["contrasts"][before + " -> " + after] = {"n": len(ids), "status": "unresolved"}
                continue
            delta = [int(b[u]) - int(a[u]) for u in ids]
            boot = sorted(100 * sum(rng.choices(delta, k=len(delta))) / len(delta) for _ in range(2000))
            result["contrasts"][before + " -> " + after] = {
                "n": len(ids),
                "delta_pp": 100 * sum(delta) / len(delta),
                "corrected_errors": delta.count(1),
                "introduced_errors": delta.count(-1),
                "paired_bootstrap_95ci_pp": [boot[49], boot[1949]],
                "bootstrap_replicates": 2000,
            }
        report[benchmark] = result
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--judge-config", default=Path(__file__).resolve().parents[1] / "judge_config.json")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    root = Path(args.input_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for f in sorted(root.glob("*/answers.jsonl")) for r in read(f)]
    assert rows and all(not r.get("error") and r["pred"].strip() for r in rows)
    keyed(rows, ("uid", "condition"))
    cfg = json.loads(Path(args.judge_config).read_text())
    assert cfg["model"] == "gemini-2.5-flash-lite" and cfg["temperature"] == 0 and cfg["max_tokens"] == 256
    scores_path = out / "scores.jsonl"
    scores = keyed(read(scores_path), ("uid", "condition"))
    manifest = {
        "input_files": {str(f): sha(f) for f in sorted(root.glob("*/answers.jsonl"))},
        "judge_config_sha256": sha(args.judge_config),
        "score_code_sha256": sha(__file__),
        "fallback": "Same correctness criteria/model/temp; boolean-only output after primary format/truncation failure; logged per record",
    }
    mf = out / "manifest.json"
    if mf.exists() and json.loads(mf.read_text()) != manifest:
        raise ValueError("Scoring inputs/protocol changed")
    mf.write_text(json.dumps(manifest, indent=2))

    def judge(row):
        base = {k: row[k] for k in ["uid", "condition", "benchmark"]}
        value = rule(row)
        if value is not None:
            return {**base, "correct": value, "method": "conservative_rule"}
        payload = {k: row[k] for k in ["uid", "benchmark", "pred", "answer"]}
        payload["options"] = options(row)
        if not payload["options"]:
            payload["eval_prompt"] = row["eval_prompt"]
        attempts = []
        for attempt in range(3):
            instruction = cfg["system_instruction"]
            if attempt:
                instruction = (
                    instruction.split("Return ONLY JSON with keys:")[0]
                    + "Return only one JSON object with the single key correct (boolean). Do not output explanations or normalized answers."
                )
            body = {
                "model": cfg["model"],
                "temperature": 0,
                "max_tokens": 256,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
            }
            request = urllib.request.Request(
                os.environ["JUDGE_URL"],
                data=json.dumps(body).encode(),
                headers={
                    **auth_headers(),
                    "Content-Type": "application/json",
                    "User-Agent": "pipeline-ablation-evaluation/1.0",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    data = json.load(response)
                assert data["model"] == cfg["model"]
                choice = data["choices"][0]
                raw = choice["message"]["content"].strip()
                parsed, end = json.JSONDecoder().raw_decode(raw)
                assert "{" not in raw[end:] and type(parsed.get("correct")) is bool
                return {
                    **base,
                    "correct": parsed["correct"],
                    "method": cfg["model"],
                    "judge": parsed,
                    "format_fallback": bool(attempt),
                    "attempts_before_success": attempts,
                    "usage": data.get("usage"),
                    "finish_reason": choice.get("finish_reason"),
                    "raw_output": raw,
                }
            except Exception as error:
                attempts.append({"attempt": attempt + 1, "error_type": type(error).__name__})
                time.sleep(1)
        return {**base, "correct": None, "method": "unresolved", "attempts": attempts}

    pending = [r for r in rows if (r["uid"], r["condition"]) not in scores]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(judge, pending), 1):
            if result["correct"] is None:
                append(out / "errors.jsonl", result)
            else:
                append(scores_path, result)
                scores[(result["uid"], result["condition"])] = result
            if i % 50 == 0:
                print(json.dumps({"processed": i, "pending_at_start": len(pending)}), flush=True)
    report = {
        "status": "complete" if len(scores) == len(rows) else "incomplete",
        "total_responses": len(rows),
        "valid_scores": len(scores),
        "benchmarks": paired_report(rows, scores),
    }
    (out / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"status": report["status"], "valid_scores": len(scores)}))
    if report["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
