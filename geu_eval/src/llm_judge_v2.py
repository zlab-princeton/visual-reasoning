#!/usr/bin/env python3
"""
LLM-as-judge evaluator for mixed-format QA JSONLs.

Supports:
1) tqdm progress bars
2) Batch evaluation over a root directory:
   - recursively finds outputs.all.jsonl (or any name you choose)
   - writes judged + summary next to each file
3) Single-file mode still supported
4) Rover special-case:
   - If benchmark == "Rover" and problem_type == "embodied" (from obj or meta),
     those rows are IGNORED in metrics (and by default also skipped for judging to save API calls).
   - Reports Rover subtype accuracy (best-effort) on remaining Rover rows.

Usage (single file):
  export GEMINI_API_KEY="TO_BE_FILLED_GEMINI_KEY"
  python llm_judge_eval.py \
    --input_jsonl  runs/example/outputs.all.jsonl \
    --out_jsonl    runs/example/outputs.judged.jsonl \
    --out_summary  runs/example/outputs.summary.json \
    --model gemini-2.0-flash \
    --resume

Usage (batch):
  python llm_judge_eval.py \
    --root_dir runs \
    --find_name outputs.all.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from google import genai
from google.genai import types


# ----------------------------
# Text normalization utilities
# ----------------------------

_LETTER_RE = re.compile(r"^\s*([A-H])[\)\.\:\s]+", re.IGNORECASE)
_SINGLE_LETTER_RE = re.compile(r"^\s*([A-H])\s*$", re.IGNORECASE)


def _norm(s: Optional[str]) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" \t\r\n\"'`")
    return s


def _soft_norm(s: str) -> str:
    s = _norm(s).lower()
    s = re.sub(r"[\.!\?]+$", "", s)
    s = s.replace("(", " ").replace(")", " ").replace("[", " ").replace("]", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_letter_answer(s: str) -> Optional[str]:
    s0 = _norm(s)
    m = _SINGLE_LETTER_RE.match(s0)
    if m:
        return m.group(1).upper()
    m = _LETTER_RE.match(s0)
    if m:
        return m.group(1).upper()
    return None


def _coerce_options_list(x: Any) -> Optional[List[str]]:
    """Try to turn x into a list[str]. Accepts list, tuple, or stringified list."""
    if x is None:
        return None

    # already a list/tuple
    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            return None
        out: List[str] = []
        for v in x:
            # sometimes options are dicts like {"label":"A","text":"..."}
            if isinstance(v, dict):
                # prefer common fields
                for k in ("text", "content", "option", "answer", "value", "label"):
                    if k in v and v[k] is not None:
                        out.append(str(v[k]))
                        break
                else:
                    out.append(str(v))
            else:
                out.append(str(v))
        return out if out else None

    # stringified list
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return None
        # try JSON first
        try:
            y = json.loads(s)
            if isinstance(y, list):
                return [str(v) for v in y]
        except Exception:
            pass
        # try python-like list with single quotes
        if s.startswith("[") and s.endswith("]"):
            try:
                y = json.loads(s.replace("'", '"'))
                if isinstance(y, list):
                    return [str(v) for v in y]
            except Exception:
                # very last resort: comma split
                inside = s[1:-1]
                parts = [p.strip().strip("\"'") for p in inside.split(",") if p.strip()]
                return parts if parts else None

    return None


def _extract_options(obj: Dict[str, Any]) -> List[str]:
    """
    Try to get options from multiple places:
      - obj["options"] / obj["answer_options"] / obj["choices"]
      - obj["meta"]["options"] / obj["meta"]["answer_options"] / obj["meta"]["choices"]
      - parsing eval_prompt: "Options: [...]" (fallback)
    """
    meta = obj.get("meta") or {}

    # 1) structured fields (top-level + meta)
    candidate_keys = [
        ("obj", "options"),
        ("obj", "answer_options"),
        ("obj", "choices"),
        ("meta", "options"),
        ("meta", "answer_options"),
        ("meta", "choices"),
        ("meta", "option"),  # sometimes singular but stored as list/string
        ("obj", "option"),
    ]

    for scope, k in candidate_keys:
        x = obj.get(k) if scope == "obj" else meta.get(k)
        opts = _coerce_options_list(x)
        if opts:
            return [str(o) for o in opts]

    # 2) parse eval_prompt "Options: [...]"
    ep = obj.get("eval_prompt") or ""
    m = re.search(r"Options:\s*(\[[\s\S]*?\])\s*$", ep.strip(), flags=re.MULTILINE)
    if m:
        raw = m.group(1)
        opts = _coerce_options_list(raw)
        if opts:
            return opts

    return []


def _option_letter_to_text(letter: str, options: List[str]) -> Optional[str]:
    idx = ord(letter) - ord("A")
    if 0 <= idx < len(options):
        return options[idx]
    return None


def _best_option_match(text: str, options: List[str]) -> Optional[int]:
    t = _soft_norm(text)
    if not t or not options:
        return None
    opts_soft = [_soft_norm(o) for o in options]

    for i, o in enumerate(opts_soft):
        if t == o:
            return i

    for i, o in enumerate(opts_soft):
        if t in o or o in t:
            return i

    return None


# ----------------------------
# Rover filtering + subtype
# ----------------------------

def _get_problem_type(obj: Dict[str, Any]) -> str:
    meta = obj.get("meta") or {}
    pt = obj.get("problem_type") or meta.get("problem_type") or ""
    return str(pt)


def _should_skip_for_metrics(obj: Dict[str, Any]) -> bool:
    """
    Skip Rover embodied from metrics.
    """
    if str(obj.get("benchmark", "")) != "Rover":
        return False
    return _get_problem_type(obj) == "embodied"


def _get_rover_subtype(obj: Dict[str, Any]) -> str:
    """
    Best-effort subtype extraction for Rover.
    Tries several keys in obj / meta; falls back to problem_type; else 'unknown'.
    """
    meta = obj.get("meta") or {}

    # common candidates; extend as your schema needs
    candidates = [
        ("obj", "subtype"),
        ("meta", "subtype"),
        ("obj", "task"),
        ("meta", "task"),
        ("obj", "category"),
        ("meta", "category"),
        ("obj", "type"),
        ("meta", "type"),
        ("obj", "question_type"),
        ("meta", "question_type"),
        ("obj", "scenario"),
        ("meta", "scenario"),
    ]

    for scope, k in candidates:
        v = obj.get(k) if scope == "obj" else meta.get(k)
        if v is not None and str(v).strip():
            return str(v)

    pt = _get_problem_type(obj)
    if pt.strip():
        return pt

    return "unknown"


# ----------------------------
# Heuristic scoring
# ----------------------------

@dataclass
class HeuristicResult:
    decided: bool
    correct: bool
    method: str
    normalized_pred: str
    normalized_answer: str


def heuristic_judge(obj: Dict[str, Any]) -> HeuristicResult:
    pred = _norm(obj.get("pred"))
    ans = _norm(obj.get("answer"))

    np = _soft_norm(pred)
    na = _soft_norm(ans)

    if obj.get("error"):
        return HeuristicResult(True, False, "error_present", pred, ans)

    if not np:
        return HeuristicResult(True, False, "empty_pred", pred, ans)

    if np == na and na != "":
        return HeuristicResult(True, True, "soft_exact_match", pred, ans)

    options = _extract_options(obj)

    p_letter = _extract_letter_answer(pred)
    a_letter = _extract_letter_answer(ans)

    if p_letter and a_letter:
        return HeuristicResult(True, p_letter == a_letter, "letter_vs_letter", pred, ans)

    if p_letter and options:
        mapped = _option_letter_to_text(p_letter, options)
        if mapped is not None:
            if _soft_norm(mapped) == na and na != "":
                return HeuristicResult(True, True, "pred_letter_mapped_to_text", mapped, ans)

    if a_letter and options:
        mapped = _option_letter_to_text(a_letter, options)
        if mapped is not None:
            if np == _soft_norm(mapped):
                return HeuristicResult(True, True, "answer_letter_mapped_to_text", pred, mapped)

    if options:
        pi = _best_option_match(pred, options)
        ai = _best_option_match(ans, options)
        if pi is not None and ai is not None:
            return HeuristicResult(True, pi == ai, "option_index_match", pred, ans)

    return HeuristicResult(False, False, "needs_llm", pred, ans)


# ----------------------------
# LLM Judge prompt + call
# ----------------------------

SYSTEM_INSTRUCTION = """You are a strict evaluation judge for QA tasks.

Goal: decide if the model prediction should be counted as correct for the given sample.

Rules:
- If options are provided, the prediction is correct iff it clearly selects the same option as the ground-truth answer.
  - Accept either option letter (A, B, C...) or the option text, as long as it maps unambiguously.
- Be robust to minor formatting differences (case, punctuation, whitespace).
- For open-ended answers without options, mark correct only if the prediction is semantically equivalent to the ground truth.
- If prediction is ambiguous, incomplete, or picks multiple conflicting answers, mark incorrect.
- Do NOT be lenient: if you are unsure, mark incorrect.

Return ONLY JSON with keys:
  correct: boolean
  matched_option_index: integer or null  (0-based if options exist)
  normalized_pred: string
  normalized_answer: string
  rationale: string  (one short sentence)
"""


def build_judge_payload(obj: Dict[str, Any]) -> Dict[str, Any]:
    options = _extract_options(obj)
    payload = {
        "uid": obj.get("uid"),
        "benchmark": obj.get("benchmark"),
        "split": obj.get("split"),
        "options": options,
        "pred": obj.get("pred", ""),
        "answer": obj.get("answer", ""),
    }
    # Only include eval_prompt when options are absent (saves tokens + reduces leakage)
    if not options:
        payload["eval_prompt"] = obj.get("eval_prompt", "")
    return payload


async def judge_with_gemini(
    aclient: Any,
    model: str,
    obj: Dict[str, Any],
    timeout_s: float,
    max_retries: int,
) -> Dict[str, Any]:
    payload = build_judge_payload(obj)
    contents = json.dumps(payload, ensure_ascii=False)

    config = types.GenerateContentConfig(
        temperature=0.0,
        max_output_tokens=256,
        response_mime_type="application/json",
        system_instruction=SYSTEM_INSTRUCTION,
    )

    last_err: Optional[str] = None
    for attempt in range(max_retries + 1):
        try:
            resp = await asyncio.wait_for(
                aclient.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                ),
                timeout=timeout_s,
            )
            text = (getattr(resp, "text", None) or "").strip()
            m = re.search(r"\{[\s\S]*\}", text)
            if m:
                text = m.group(0)
            data = json.loads(text)

            correct = bool(data.get("correct", False))
            moi = data.get("matched_option_index", None)
            if moi is not None:
                try:
                    moi = int(moi)
                except Exception:
                    moi = None

            return {
                "correct": correct,
                "matched_option_index": moi,
                "normalized_pred": str(data.get("normalized_pred", _norm(obj.get("pred")))),
                "normalized_answer": str(data.get("normalized_answer", _norm(obj.get("answer")))),
                "rationale": str(data.get("rationale", "")).strip(),
                "raw_judge_json": data,
            }
        except Exception as e:
            last_err = repr(e)
            if attempt < max_retries:
                await asyncio.sleep(0.8 * (2 ** attempt))
                continue
            break

    return {
        "correct": False,
        "matched_option_index": None,
        "normalized_pred": _norm(obj.get("pred")),
        "normalized_answer": _norm(obj.get("answer")),
        "rationale": "judge_failed",
        "judge_error": last_err,
    }


# ----------------------------
# IO helpers
# ----------------------------

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_done_uids(out_jsonl: str) -> set:
    done = set()
    if not os.path.exists(out_jsonl):
        return done
    with open(out_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                done.add((obj.get("uid"), obj.get("sample_idx")))
            except Exception:
                continue
    return done


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Summary metrics:
      - overall acc (after filtering Rover/embodied)
      - by benchmark+split acc
      - rover_by_subtype acc (best-effort subtype extraction; after filtering embodied)
      - counts of skipped rows
    """
    total = 0
    correct = 0

    by_bench: Dict[str, Dict[str, int]] = {}
    rover_by_subtype: Dict[str, Dict[str, int]] = {}

    skipped_rover_embodied = 0

    for r in rows:
        if _should_skip_for_metrics(r):
            skipped_rover_embodied += 1
            continue

        j = r.get("judge") or {}
        c = bool(j.get("correct", False))
        b = str(r.get("benchmark", ""))
        s = str(r.get("split", ""))
        key = f"{b}::{s}"

        total += 1
        correct += int(c)

        if key not in by_bench:
            by_bench[key] = {"total": 0, "correct": 0}
        by_bench[key]["total"] += 1
        by_bench[key]["correct"] += int(c)

        if b == "Rover":
            st = _get_rover_subtype(r)
            if st not in rover_by_subtype:
                rover_by_subtype[st] = {"total": 0, "correct": 0}
            rover_by_subtype[st]["total"] += 1
            rover_by_subtype[st]["correct"] += int(c)

    out: Dict[str, Any] = {
        "total": total,
        "correct": correct,
        "acc": (correct / total) if total else 0.0,
        "skipped": {
            "rover_embodied": skipped_rover_embodied,
        },
        "by_benchmark_split": {
            k: {**v, "acc": (v["correct"] / v["total"]) if v["total"] else 0.0}
            for k, v in sorted(by_bench.items(), key=lambda x: x[0])
        },
    }

    if rover_by_subtype:
        out["rover_by_subtype"] = {
            k: {**v, "acc": (v["correct"] / v["total"]) if v["total"] else 0.0}
            for k, v in sorted(rover_by_subtype.items(), key=lambda x: x[0])
        }

    return out


# ----------------------------
# Core evaluation for one file
# ----------------------------

async def eval_one_jsonl(
    aclient: Any,
    args: argparse.Namespace,
    input_jsonl: str,
    out_jsonl: str,
    out_summary: str,
) -> None:
    rows = read_jsonl(input_jsonl)
    done = load_done_uids(out_jsonl) if args.resume else set()

    sem = asyncio.Semaphore(args.max_concurrency)

    async def process_one(obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        key = (obj.get("uid"), obj.get("sample_idx"))
        if key in done:
            return None

        # Skip Rover embodied rows entirely to save judge calls (still written to out_jsonl)
        if _should_skip_for_metrics(obj):
            obj["judge"] = {
                "correct": False,
                "method": "skipped_rover_embodied",
                "normalized_pred": _norm(obj.get("pred")),
                "normalized_answer": _norm(obj.get("answer")),
                "matched_option_index": None,
                "rationale": "skipped from metrics",
            }
            return obj

        h = heuristic_judge(obj)
        judge = {
            "correct": h.correct,
            "method": h.method,
            "normalized_pred": h.normalized_pred,
            "normalized_answer": h.normalized_answer,
            "matched_option_index": None,
            "rationale": "",
        }

        if h.decided:
            obj["judge"] = judge
            return obj

        async with sem:
            j = await judge_with_gemini(
                aclient=aclient,
                model=args.model,
                obj=obj,
                timeout_s=args.timeout_s,
                max_retries=args.max_retries,
            )
        judge.update(j)
        judge["method"] = "gemini_judge"
        obj["judge"] = judge
        return obj

    # tqdm progress bar: counts ALL rows; completed includes resumed rows too.
    pbar = tqdm(total=len(rows), desc=os.path.relpath(input_jsonl), dynamic_ncols=True)

    pending: List[asyncio.Task] = []
    buffer: List[Dict[str, Any]] = []

    # Pre-advance for resumed items (optional, but nice)
    if done:
        already = 0
        for obj in rows:
            if (obj.get("uid"), obj.get("sample_idx")) in done:
                already += 1
        if already:
            pbar.update(already)

    for obj in rows:
        if (obj.get("uid"), obj.get("sample_idx")) in done:
            continue

        pending.append(asyncio.create_task(process_one(obj)))

        if len(pending) >= args.flush_every:
            for t in asyncio.as_completed(pending):
                r = await t
                if r is not None:
                    buffer.append(r)
                pbar.update(1)
            pending = []
            if buffer:
                append_jsonl(out_jsonl, buffer)
                buffer = []

    for t in asyncio.as_completed(pending):
        r = await t
        if r is not None:
            buffer.append(r)
        pbar.update(1)

    if buffer:
        append_jsonl(out_jsonl, buffer)

    pbar.close()

    # summary from out_jsonl (authoritative)
    final_rows = read_jsonl(out_jsonl)
    summary = summarize(final_rows)
    os.makedirs(os.path.dirname(out_summary) or ".", exist_ok=True)
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[DONE] {input_jsonl}  acc={summary['acc']:.4f}  total={summary['total']}  skipped_rover_embodied={summary['skipped']['rover_embodied']}")


# ----------------------------
# Batch discovery
# ----------------------------

def find_jsonls(root_dir: str, find_name: str) -> List[str]:
    hits: List[str] = []
    for dp, _, fnames in os.walk(root_dir):
        for fn in fnames:
            if fn == find_name:
                hits.append(os.path.join(dp, fn))
    hits.sort()
    return hits


# ----------------------------
# Main
# ----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    # single-file mode
    p.add_argument("--input_jsonl", default=None)
    p.add_argument("--out_jsonl", default=None)
    p.add_argument("--out_summary", default=None)

    # batch mode
    p.add_argument("--root_dir", default=None, help="If set, recursively evaluate all matching JSONLs under this root.")
    p.add_argument("--find_name", default="outputs.all.jsonl", help="Filename to find under root_dir.")
    p.add_argument("--out_name_jsonl", default="outputs.judged.jsonl", help="Output JSONL name (written next to each found file).")
    p.add_argument("--out_name_summary", default="outputs.summary.json", help="Output summary name (written next to each found file).")

    p.add_argument("--model", default="gemini-2.0-flash", help="e.g., gemini-2.0-flash")
    p.add_argument("--api_key", default=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    p.add_argument("--max_concurrency", type=int, default=16)
    p.add_argument("--timeout_s", type=float, default=60.0)
    p.add_argument("--max_retries", type=int, default=2)
    p.add_argument("--flush_every", type=int, default=256)
    p.add_argument("--resume", action="store_true")

    args = p.parse_args()
    if not args.api_key:
        raise SystemExit("Missing API key: set GEMINI_API_KEY (or pass --api_key).")

    # validate mode
    if args.root_dir is None:
        # single-file mode requires the three paths
        if not (args.input_jsonl and args.out_jsonl and args.out_summary):
            raise SystemExit(
                "Provide either --root_dir (batch mode) OR --input_jsonl/--out_jsonl/--out_summary (single-file mode)."
            )

    return args


async def main_async(args: argparse.Namespace) -> None:
    async with genai.Client(api_key=args.api_key).aio as aclient:
        if args.root_dir:
            jsonls = find_jsonls(args.root_dir, args.find_name)
            if not jsonls:
                raise SystemExit(f"No files named '{args.find_name}' found under {args.root_dir}")

            file_bar = tqdm(total=len(jsonls), desc="Files", dynamic_ncols=True)

            for inp in jsonls:
                out_dir = os.path.dirname(inp)
                out_jsonl = os.path.join(out_dir, args.out_name_jsonl)
                out_summary = os.path.join(out_dir, args.out_name_summary)

                await eval_one_jsonl(
                    aclient=aclient,
                    args=args,
                    input_jsonl=inp,
                    out_jsonl=out_jsonl,
                    out_summary=out_summary,
                )
                file_bar.update(1)

            file_bar.close()
        else:
            await eval_one_jsonl(
                aclient=aclient,
                args=args,
                input_jsonl=args.input_jsonl,
                out_jsonl=args.out_jsonl,
                out_summary=args.out_summary,
            )


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main_async(args))
