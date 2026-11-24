"""Conservative first-pass scoring. Unresolved answers are NOT counted wrong."""

import argparse, json, re, collections, hashlib
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
a = p.parse_args()
out = a.root / "scoring"
out.mkdir(exist_ok=True)


def norm(s):
    s = str(s).strip().replace("$", "").replace("\\,", "")
    for _ in range(4):
        s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]*)\}", r"\1", s)
    return re.sub(r"\s+", " ", s).strip(" .").casefold()


def final(s):
    # Only use an explicit nonempty final box, or a direct short answer.
    boxes = []
    for m in re.finditer(r"\\boxed\{", s):
        start = m.end()
        depth = 1
        for i in range(start, len(s)):
            depth += (s[i] == "{") - (s[i] == "}")
            if depth == 0:
                if s[start:i].strip():
                    boxes.append(s[start:i])
                break
    if boxes:
        return boxes[-1]
    s = re.sub(r"^\s*<answer>\s*|\s*</answer>\s*$", "", s).strip()
    if len(s) <= 100 and "\n" not in s:
        return s
    return None


def options(r):
    meta = r.get("meta", {})
    cs = meta.get("choices") or meta.get("options")
    if isinstance(cs, list) and cs:
        return [str(x) for x in cs]
    matches = re.findall(r"^\(?([A-H])\)\s+(.+)$", r["question"], re.M)
    if matches and [x[0] for x in matches] == [chr(65 + i) for i in range(len(matches))]:
        return [x[1] for x in matches]
    return []


def judge(r, text):
    if not text.strip():
        return False, "empty_answer", None
    value = final(text)
    if value is None:
        return None, "needs_semantic_judge", None
    pv, gt = norm(value), norm(r["answer"])
    cs = options(r)
    if not pv:
        return None, "needs_semantic_judge", value
    if pv == gt:
        return True, "exact_final_answer", value
    if cs:

        def index(t):
            n = norm(t)
            matches = [i for i, c in enumerate(cs) if norm(c) == n]
            if len(matches) == 1:
                return matches[0]
            if re.fullmatch(r"\(?[a-h]\)?", n):
                i = ord(n.strip("()")) - 97
                if i < len(cs):
                    return i
            return None

        pi, gi = index(value), index(r["answer"])
        if pi is not None and gi is not None:
            return pi == gi, "exact_option", value
    if re.fullmatch(r"\(?[a-h]\)?", pv) and re.fullmatch(r"\(?[a-h]\)?", gt):
        return pv.strip("()") == gt.strip("()"), "direct_letter", value
    if pv in ["yes", "no", "true", "false"] and gt in ["yes", "no", "true", "false"]:
        return pv == gt, "direct_boolean", value
    if r["benchmark"] == "MathVista" and not cs and re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", pv):
        try:
            meta = r["meta"]
            if meta["answer_type"] == "integer":
                return int(float(pv)) == int(float(gt)), "mathvista_integer", value
            if meta["answer_type"] == "float":
                n = int(meta["precision"])
                return round(float(pv), n) == round(float(gt), n), "mathvista_precision", value
        except (ValueError, TypeError, OverflowError):
            pass
    return None, "needs_semantic_judge", value


files = [
    f for tag in ("full", "remaining") for f in sorted((a.root / "runs" / tag).glob("outputs.rank*.jsonl"))
]
if not files:
    p.error("No Janus output shards under runs/full or runs/remaining")
summary = {}
seen = set()
pending = 0
total = 0
with (
    (out / "rules.jsonl").open("w", encoding="utf-8") as results,
    (out / "needs_semantic_judge.jsonl").open("w", encoding="utf-8") as todo,
):
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            assert r["uid"] not in seen
            seen.add(r["uid"])
            for condition, key in [("baseline", "baseline_pred"), ("augmented", "pred")]:
                correct, method, value = judge(r, r[key])
                b = r["benchmark"]
                counts = summary.setdefault(b, {}).setdefault(
                    condition, {"total": 0, "correct": 0, "incorrect": 0, "unresolved": 0}
                )
                counts["total"] += 1
                counts["unresolved" if correct is None else "correct" if correct else "incorrect"] += 1
                result = {
                    "uid": r["uid"],
                    "benchmark": b,
                    "condition": condition,
                    "correct": correct,
                    "method": method,
                    "extracted": value,
                }
                results.write(json.dumps(result, ensure_ascii=False) + "\n")
                total += 1
                if correct is None:
                    payload = {
                        "uid": r["uid"],
                        "benchmark": b,
                        "condition": condition,
                        "question": r.get("eval_prompt", r["question"]),
                        "options": options(r),
                        "answer": r["answer"],
                        "pred": r[key],
                        "source_images": r["source_images"],
                        "meta": r["meta"],
                    }
                    todo.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    pending += 1
report = {
    "status": "rule_pass_complete_semantic_judge_pending",
    "paired_samples": len(seen),
    "responses": total,
    "resolved": total - pending,
    "unresolved": pending,
    "benchmarks": summary,
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(out / "rules_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "benchmarks"}))
