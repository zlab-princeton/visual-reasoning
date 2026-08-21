#!/usr/bin/env python3
"""
LLM-as-judge evaluator for mixed-format QA JSONLs.

Supports:
  - Gemini (gemini-2.0-flash, gemini-3-flash-preview, etc.)
  - OpenAI  (gpt-5-mini, gpt-4o, etc.)

Usage (single file, Gemini):
  export GEMINI_API_KEY="TO_BE_FILLED_GEMINI_KEY"
  python llm_judge_eval.py \
    --input_jsonl runs/example/outputs.all.jsonl \
    --out_jsonl   runs/example/outputs.judged.jsonl \
    --out_summary runs/example/outputs.summary.json \
    --provider gemini --model gemini-2.0-flash \
    --resume

Usage (single file, OpenAI):
  export OPENAI_API_KEY="TO_BE_FILLED_OPENAI_KEY"
  python llm_judge_eval.py \
    --input_jsonl runs/example/outputs.all.jsonl \
    --out_jsonl   runs/example/outputs.judged.jsonl \
    --out_summary runs/example/outputs.summary.json \
    --provider openai --model gpt-5-mini \
    --resume

Usage (batch):
  python llm_judge_eval.py \
    --root_dir runs \
    --find_name outputs.all.jsonl \
    --provider openai --model gpt-5-mini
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
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            return None
        out: List[str] = []
        for v in x:
            if isinstance(v, dict):
                for k in ("text", "content", "option", "answer", "value", "label"):
                    if k in v and v[k] is not None:
                        out.append(str(v[k]))
                        break
                else:
                    out.append(str(v))
            else:
                out.append(str(v))
        return out if out else None
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return None
        try:
            y = json.loads(s)
            if isinstance(y, list):
                return [str(v) for v in y]
        except Exception:
            pass
        if s.startswith("[") and s.endswith("]"):
            try:
                y = json.loads(s.replace("'", '"'))
                if isinstance(y, list):
                    return [str(v) for v in y]
            except Exception:
                inside = s[1:-1]
                parts = [p.strip().strip("\"'") for p in inside.split(",") if p.strip()]
                return parts if parts else None
    return None


def _extract_options(obj: Dict[str, Any]) -> List[str]:
    meta = obj.get("meta") or {}
    candidate_keys = [
        ("obj", "options"), ("obj", "answer_options"), ("obj", "choices"),
        ("meta", "options"), ("meta", "answer_options"), ("meta", "choices"),
        ("meta", "option"), ("obj", "option"),
    ]
    for scope, k in candidate_keys:
        x = obj.get(k) if scope == "obj" else meta.get(k)
        opts = _coerce_options_list(x)
        if opts:
            return [str(o) for o in opts]
    ep = obj.get("eval_prompt") or ""
    m = re.search(r"Options:\s*(\[[\s\S]*?\])\s*$", ep.strip(), flags=re.MULTILINE)
    if m:
        opts = _coerce_options_list(m.group(1))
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
    if str(obj.get("benchmark", "")) != "Rover":
        return False
    return _get_problem_type(obj) == "embodied"


def _get_rover_subtype(obj: Dict[str, Any]) -> str:
    meta = obj.get("meta") or {}
    candidates = [
        ("obj", "subtype"), ("meta", "subtype"), ("obj", "task"), ("meta", "task"),
        ("obj", "category"), ("meta", "category"), ("obj", "type"), ("meta", "type"),
        ("obj", "question_type"), ("meta", "question_type"),
        ("obj", "scenario"), ("meta", "scenario"),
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
    ans  = _norm(obj.get("answer"))
    np   = _soft_norm(pred)
    na   = _soft_norm(ans)

    if obj.get("error"):
        return HeuristicResult(True, False, "error_present", pred, ans)
    if not np:
        return HeuristicResult(True, False, "empty_pred", pred, ans)
    if np == na and na != "":
        return HeuristicResult(True, True, "soft_exact_match", pred, ans)

    options  = _extract_options(obj)
    p_letter = _extract_letter_answer(pred)
    a_letter = _extract_letter_answer(ans)

    if p_letter and a_letter:
        return HeuristicResult(True, p_letter == a_letter, "letter_vs_letter", pred, ans)
    if p_letter and options:
        mapped = _option_letter_to_text(p_letter, options)
        if mapped is not None and _soft_norm(mapped) == na and na != "":
            return HeuristicResult(True, True, "pred_letter_mapped_to_text", mapped, ans)
    if a_letter and options:
        mapped = _option_letter_to_text(a_letter, options)
        if mapped is not None and np == _soft_norm(mapped):
            return HeuristicResult(True, True, "answer_letter_mapped_to_text", pred, mapped)
    if options:
        pi = _best_option_match(pred, options)
        ai = _best_option_match(ans,  options)
        if pi is not None and ai is not None:
            return HeuristicResult(True, pi == ai, "option_index_match", pred, ans)

    return HeuristicResult(False, False, "needs_llm", pred, ans)


# ----------------------------
# LLM Judge prompt
# ----------------------------

SYSTEM_INSTRUCTION = """You are a strict evaluation judge for visual QA tasks.

You will receive:
  - The question text and answer options (if any)
  - The source image(s) from the original question
  - The model's prediction (pred) and the ground-truth answer

Goal: decide if the model prediction should be counted as correct.

Rules:
- If options are provided, the prediction is correct iff it clearly selects the same option as the ground-truth answer.
  - Accept either option letter (A, B, C...) or the option text, as long as it maps unambiguously.
- Be robust to minor formatting differences (case, punctuation, whitespace).
- For open-ended answers, mark correct only if the prediction is semantically equivalent to the ground truth.
  Use the images to verify when the answer depends on visual content.
- If prediction is ambiguous, incomplete, or picks multiple conflicting answers, mark incorrect.
- Do NOT be lenient: if you are unsure, mark incorrect.

Return ONLY JSON with keys:
  correct: boolean
  matched_option_index: integer or null  (0-based if options exist)
  normalized_pred: string
  normalized_answer: string
  rationale: string  (one short sentence)
"""


def build_judge_payload(obj: Dict[str, Any]) -> tuple:
    """
    Returns (text_payload: str, images: List[PIL.Image]).

    text_payload — JSON with question, options, pred, answer.
    images       — source images loaded from disk (up to 4, to stay within token budget).
                   Empty list if no images found or loading fails.

    Passing images lets the judge verify answers that depend on visual content,
    e.g. "what is the value in column 3?" where the answer is only checkable
    from the chart/figure.
    """
    from PIL import Image as _PIL
    options = _extract_options(obj)
    payload = {
        "uid":        obj.get("uid"),
        "benchmark":  obj.get("benchmark"),
        "question":   obj.get("eval_prompt", ""),   # always include
        "options":    options,
        "pred":       obj.get("pred", ""),
        "answer":     obj.get("answer", ""),
    }

    # Load source images (cap at 4 to stay within token budget)
    images = []
    for p in (obj.get("source_images") or [])[:4]:
        if not p or not os.path.exists(str(p)):
            continue
        try:
            images.append(_PIL.open(str(p)).convert("RGB"))
        except Exception:
            pass

    return json.dumps(payload, ensure_ascii=False), images


def _build_error_analysis_payload(obj: Dict[str, Any]) -> tuple:
    """
    Returns (text_payload: str, images: List[PIL.Image]).

    Includes source images + helper image so the model can truly judge
    whether the generated image matched the hint (bad_image detection).
    """
    from PIL import Image as _PIL
    gen_hint     = obj.get("gen_hint") or ""
    out_image    = obj.get("output_image")
    pred         = obj.get("pred") or ""
    answer       = obj.get("answer") or ""
    eval_p       = obj.get("eval_prompt") or ""
    pipeline_err = obj.get("error")

    payload = {
        "question":       eval_p[:300] if eval_p else "",
        "gen_hint":       gen_hint,
        "image_generated": bool(out_image and os.path.exists(str(out_image))),
        "pred":           pred,
        "answer":         answer,
        "pipeline_error": pipeline_err,
    }

    # Load images: source images (cap 3) + helper image last
    images = []
    for p in (obj.get("source_images") or [])[:3]:
        if not p or not os.path.exists(str(p)):
            continue
        try:
            images.append(_PIL.open(str(p)).convert("RGB"))
        except Exception:
            pass

    if out_image and os.path.exists(str(out_image)):
        try:
            img = _PIL.open(str(out_image)).convert("RGB")
            images.append(img)
            payload["helper_image_position"] = len(images)  # 1-indexed, for prompt clarity
        except Exception:
            pass

    return json.dumps(payload, ensure_ascii=False), images


def _parse_judge_response(text: str, obj: Dict[str, Any]) -> Dict[str, Any]:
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
        "correct":              correct,
        "matched_option_index": moi,
        "normalized_pred":      str(data.get("normalized_pred",   _norm(obj.get("pred")))),
        "normalized_answer":    str(data.get("normalized_answer", _norm(obj.get("answer")))),
        "rationale":            str(data.get("rationale", "")).strip(),
        "raw_judge_json":       data,
    }


# ----------------------------
# Provider-specific judge calls
# ----------------------------

async def _judge_gemini(
    aclient: Any,
    model: str,
    obj: Dict[str, Any],
    timeout_s: float,
    max_retries: int,
) -> Dict[str, Any]:
    import io as _io
    from google.genai import types  # type: ignore
    text_payload, images = build_judge_payload(obj)
    config = types.GenerateContentConfig(
        temperature=0.0,
        max_output_tokens=256,
        response_mime_type="application/json",
        system_instruction=SYSTEM_INSTRUCTION,
    )
    # Build multimodal contents: images first, then text payload
    parts: List[Any] = []
    for img in images:
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"))
    parts.append(text_payload)

    last_err: Optional[str] = None
    for attempt in range(max_retries + 1):
        try:
            resp = await asyncio.wait_for(
                aclient.models.generate_content(
                    model=model, contents=parts, config=config,
                ),
                timeout=timeout_s,
            )
            return _parse_judge_response((resp.text or "").strip(), obj)
        except Exception as e:
            last_err = repr(e)
            if attempt < max_retries:
                await asyncio.sleep(0.8 * (2 ** attempt))
    return {
        "correct": False, "matched_option_index": None,
        "normalized_pred":   _norm(obj.get("pred")),
        "normalized_answer": _norm(obj.get("answer")),
        "rationale": "judge_failed", "judge_error": last_err,
    }


async def _judge_openai(
    aclient: Any,
    model: str,
    obj: Dict[str, Any],
    timeout_s: float,
    max_retries: int,
) -> Dict[str, Any]:
    import io as _io, base64 as _b64
    text_payload, images = build_judge_payload(obj)

    # Build multimodal user content: images first, then text payload
    content: List[Any] = []
    for img in images:
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        b64 = _b64.b64encode(buf.getvalue()).decode()
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"}})
    content.append({"type": "text", "text": text_payload})

    last_err: Optional[str] = None
    for attempt in range(max_retries + 1):
        try:
            resp = await asyncio.wait_for(
                aclient.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_INSTRUCTION},
                        {"role": "user",   "content": content},
                    ],
                    temperature=0.0,
                    max_tokens=256,
                    response_format={"type": "json_object"},
                ),
                timeout=timeout_s,
            )
            text = (resp.choices[0].message.content or "").strip()
            return _parse_judge_response(text, obj)
        except Exception as e:
            last_err = repr(e)
            if attempt < max_retries:
                await asyncio.sleep(0.8 * (2 ** attempt))
    return {
        "correct": False, "matched_option_index": None,
        "normalized_pred":   _norm(obj.get("pred")),
        "normalized_answer": _norm(obj.get("answer")),
        "rationale": "judge_failed", "judge_error": last_err,
    }


async def judge_one(
    provider: str,
    aclient: Any,
    model: str,
    obj: Dict[str, Any],
    timeout_s: float,
    max_retries: int,
) -> Dict[str, Any]:
    if provider == "gemini":
        return await _judge_gemini(aclient, model, obj, timeout_s, max_retries)
    elif provider == "openai":
        return await _judge_openai(aclient, model, obj, timeout_s, max_retries)
    else:
        raise ValueError(f"Unknown provider: {provider!r}")


# ----------------------------
# Error analysis
# ----------------------------

ERROR_CATEGORIES = [
    "bad_hint",       # gen_hint is irrelevant / off-topic / unhelpful for the question
    "bad_image",      # image doesn't follow the hint / poor quality / wrong content
    "bad_inference",  # hint and image are fine but final answer is wrong
    "no_image_needed",# question didn't need an image at all, plain VLM error
    "pipeline_error", # technical error (empty pred, API failure, etc.)
]

ERROR_ANALYSIS_SYSTEM = """You are an expert at analyzing failures in a 2-turn visual QA pipeline.

You will receive:
  - The source image(s) from the original question
  - The helper image generated by the pipeline (last image, if present)
  - A JSON payload with: question, gen_hint, pred, answer, pipeline_error

The pipeline works as follows:
  Turn 1 (Planner): VLM sees the source image(s) and question → produces a gen_hint
  Tool: Image generator receives the gen_hint + source images → produces a helper image
  Turn 2 (Final): VLM sees source images + helper image + question → produces final answer

Your job: given a WRONG answer, identify the ROOT CAUSE by examining the images and text.

Categories (pick exactly ONE):
  bad_hint       — The gen_hint is irrelevant, off-topic, or doesn't address what's needed
                   to answer the question. The planner misunderstood what would be helpful.
  bad_image      — The gen_hint was reasonable, but looking at the helper image it doesn't
                   follow the hint, is low quality, or lacks the needed visual information.
  bad_inference  — Both hint and helper image look reasonable for the question, but the
                   final VLM still got the answer wrong.
  no_image_needed — The question is straightforward from source images alone; the error
                    is a plain VLM reasoning failure unrelated to image generation.
  pipeline_error — Technical failure: empty pred, missing image, API error, etc.

Return ONLY JSON with keys:
  error_category: one of the five strings above
  confidence: "high" | "medium" | "low"
  rationale: one sentence explaining why you chose this category
"""


async def _analyze_error_gemini(
    aclient: Any,
    model: str,
    obj: Dict[str, Any],
    timeout_s: float,
    max_retries: int,
) -> Dict[str, Any]:
    import io as _io
    from google.genai import types  # type: ignore
    text_payload, images = _build_error_analysis_payload(obj)
    config = types.GenerateContentConfig(
        temperature=0.0,
        max_output_tokens=200,
        response_mime_type="application/json",
        system_instruction=ERROR_ANALYSIS_SYSTEM,
    )
    parts: List[Any] = []
    for img in images:
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"))
    parts.append(text_payload)

    last_err: Optional[str] = None
    for attempt in range(max_retries + 1):
        try:
            resp = await asyncio.wait_for(
                aclient.models.generate_content(model=model, contents=parts, config=config),
                timeout=timeout_s,
            )
            text = (getattr(resp, "text", None) or "").strip()
            m = re.search(r"\{[\s\S]*\}", text)
            data = json.loads(m.group(0) if m else text)
            cat = data.get("error_category", "pipeline_error")
            if cat not in ERROR_CATEGORIES:
                cat = "pipeline_error"
            return {
                "error_category": cat,
                "confidence":     str(data.get("confidence", "low")),
                "rationale":      str(data.get("rationale", "")).strip(),
            }
        except Exception as e:
            last_err = repr(e)
            if attempt < max_retries:
                await asyncio.sleep(0.8 * (2 ** attempt))
    return {"error_category": "pipeline_error", "confidence": "low",
            "rationale": f"analysis_failed: {last_err}"}


async def _analyze_error_openai(
    aclient: Any,
    model: str,
    obj: Dict[str, Any],
    timeout_s: float,
    max_retries: int,
) -> Dict[str, Any]:
    import io as _io, base64 as _b64
    text_payload, images = _build_error_analysis_payload(obj)

    content: List[Any] = []
    for img in images:
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        b64 = _b64.b64encode(buf.getvalue()).decode()
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"}})
    content.append({"type": "text", "text": text_payload})

    last_err: Optional[str] = None
    for attempt in range(max_retries + 1):
        try:
            resp = await asyncio.wait_for(
                aclient.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": ERROR_ANALYSIS_SYSTEM},
                        {"role": "user",   "content": content},
                    ],
                    temperature=0.0,
                    max_tokens=200,
                    response_format={"type": "json_object"},
                ),
                timeout=timeout_s,
            )
            text = (resp.choices[0].message.content or "").strip()
            data = json.loads(text)
            cat = data.get("error_category", "pipeline_error")
            if cat not in ERROR_CATEGORIES:
                cat = "pipeline_error"
            return {
                "error_category": cat,
                "confidence":     str(data.get("confidence", "low")),
                "rationale":      str(data.get("rationale", "")).strip(),
            }
        except Exception as e:
            last_err = repr(e)
            if attempt < max_retries:
                await asyncio.sleep(0.8 * (2 ** attempt))
    return {"error_category": "pipeline_error", "confidence": "low",
            "rationale": f"analysis_failed: {last_err}"}


async def analyze_error(
    provider: str,
    aclient: Any,
    model: str,
    obj: Dict[str, Any],
    timeout_s: float,
    max_retries: int,
) -> Dict[str, Any]:
    """Analyze root cause of a wrong answer. Only call on incorrect records."""
    if provider == "gemini":
        return await _analyze_error_gemini(aclient, model, obj, timeout_s, max_retries)
    elif provider == "openai":
        return await _analyze_error_openai(aclient, model, obj, timeout_s, max_retries)
    else:
        raise ValueError(f"Unknown provider: {provider!r}")


def summarize_error_analysis(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize error categories across all wrong interleave records."""
    counts: Dict[str, int] = {cat: 0 for cat in ERROR_CATEGORIES}
    total_wrong_with_image = 0
    total_wrong = 0

    for r in rows:
        if _should_skip_for_metrics(r):
            continue
        j = r.get("judge") or {}
        if bool(j.get("correct", False)):
            continue  # only analyze wrong answers
        total_wrong += 1
        ea = r.get("error_analysis")
        if not ea:
            continue
        cat = ea.get("error_category", "pipeline_error")
        counts[cat] = counts.get(cat, 0) + 1
        if r.get("output_image"):
            total_wrong_with_image += 1

    total_analyzed = sum(counts.values())
    return {
        "total_wrong":             total_wrong,
        "total_wrong_with_image":  total_wrong_with_image,
        "total_analyzed":          total_analyzed,
        "by_category": {
            cat: {
                "count": counts[cat],
                "pct":   round(counts[cat] / total_analyzed * 100, 1) if total_analyzed else 0.0,
            }
            for cat in ERROR_CATEGORIES
        },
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
    total = correct = 0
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
        "total": total, "correct": correct,
        "acc": (correct / total) if total else 0.0,
        "skipped": {"rover_embodied": skipped_rover_embodied},
        "by_benchmark_split": {
            k: {**v, "acc": (v["correct"] / v["total"]) if v["total"] else 0.0}
            for k, v in sorted(by_bench.items())
        },
    }
    if rover_by_subtype:
        out["rover_by_subtype"] = {
            k: {**v, "acc": (v["correct"] / v["total"]) if v["total"] else 0.0}
            for k, v in sorted(rover_by_subtype.items())
        }
    return out


# ----------------------------
# Core evaluation for one file
# ----------------------------

async def eval_one_jsonl(
    provider: str,
    aclient: Any,
    args: argparse.Namespace,
    input_jsonl: str,
    out_jsonl: str,
    out_summary: str,
) -> None:
    rows = read_jsonl(input_jsonl)
    if args.limit > 0:
        rows = rows[:args.limit]
        print(f"[judge] --limit {args.limit}: processing {len(rows)} records")
    done = load_done_uids(out_jsonl) if args.resume else set()
    sem  = asyncio.Semaphore(args.max_concurrency)

    async def process_one(obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        key = (obj.get("uid"), obj.get("sample_idx"))
        if key in done:
            return None

        if _should_skip_for_metrics(obj):
            obj["judge"] = {
                "correct": False, "method": "skipped_rover_embodied",
                "normalized_pred":   _norm(obj.get("pred")),
                "normalized_answer": _norm(obj.get("answer")),
                "matched_option_index": None,
                "rationale": "skipped from metrics",
            }
            return obj

        h = heuristic_judge(obj)
        judge = {
            "correct": h.correct, "method": h.method,
            "normalized_pred":      h.normalized_pred,
            "normalized_answer":    h.normalized_answer,
            "matched_option_index": None, "rationale": "",
        }

        if h.decided:
            obj["judge"] = judge
        else:
            async with sem:
                j = await judge_one(
                    provider=provider, aclient=aclient, model=args.model,
                    obj=obj, timeout_s=args.timeout_s, max_retries=args.max_retries,
                )
            judge.update(j)
            judge["method"] = f"{provider}_judge"
            obj["judge"] = judge

        # Error analysis: only for wrong interleave records (has gen_hint)
        # Skip if --analyze_errors not set, or if correct, or no gen_hint
        if (args.analyze_errors
                and not bool(obj["judge"].get("correct", False))
                and (obj.get("gen_hint") or obj.get("output_image") or obj.get("error"))):
            async with sem:
                ea = await analyze_error(
                    provider=provider, aclient=aclient, model=args.model,
                    obj=obj, timeout_s=args.timeout_s, max_retries=args.max_retries,
                )
            obj["error_analysis"] = ea

        return obj

    pbar = tqdm(total=len(rows), desc=os.path.relpath(input_jsonl), dynamic_ncols=True)

    if done:
        already = sum(1 for r in rows if (r.get("uid"), r.get("sample_idx")) in done)
        if already:
            pbar.update(already)

    pending: List[asyncio.Task] = []
    buffer:  List[Dict[str, Any]] = []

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

    final_rows = read_jsonl(out_jsonl)
    summary    = summarize(final_rows)
    if args.analyze_errors:
        summary["error_analysis"] = summarize_error_analysis(final_rows)
    os.makedirs(os.path.dirname(out_summary) or ".", exist_ok=True)
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    ea_str = ""
    if args.analyze_errors and "error_analysis" in summary:
        ea = summary["error_analysis"]
        top = sorted(ea["by_category"].items(), key=lambda x: -x[1]["count"])
        ea_str = "  error_analysis: " + "  ".join(
            f"{cat}={v['count']}({v['pct']}%)" for cat, v in top if v["count"] > 0
        )
    print(f"[DONE] {input_jsonl}  acc={summary['acc']:.4f}  "
          f"total={summary['total']}  "
          f"skipped_rover_embodied={summary['skipped']['rover_embodied']}"
          + (f"\n{ea_str}" if ea_str else ""))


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
    p.add_argument("--input_jsonl",  default=None)
    p.add_argument("--out_jsonl",    default=None)
    p.add_argument("--out_summary",  default=None)

    # batch mode
    p.add_argument("--root_dir",        default=None)
    p.add_argument("--find_name",       default="outputs.all.jsonl")
    p.add_argument("--out_name_jsonl",  default="outputs.judged.jsonl")
    p.add_argument("--out_name_summary",default="outputs.summary.json")

    # provider
    p.add_argument("--provider", default="gemini", choices=["gemini", "openai"],
                   help="Judge model provider")
    p.add_argument("--model",    default="gemini-2.0-flash",
                   help="Model name, e.g. gemini-2.0-flash or gpt-5-mini")
    p.add_argument("--api_key",  default="",
                   help="API key. If empty uses GEMINI_API_KEY / OPENAI_API_KEY env var.")

    p.add_argument("--max_concurrency", type=int,   default=16)
    p.add_argument("--timeout_s",       type=float, default=60.0)
    p.add_argument("--max_retries",     type=int,   default=2)
    p.add_argument("--flush_every",     type=int,   default=256)
    p.add_argument("--resume",          action="store_true")
    p.add_argument("--limit",           type=int,   default=0,
                   help="If >0, only process the first N records. "
                        "Useful for quick debug runs.")
    p.add_argument("--analyze_errors",  action="store_true",
                   help="For each wrong answer, run a second LLM call to classify "
                        "the root cause: bad_hint / bad_image / bad_inference / "
                        "no_image_needed / pipeline_error. "
                        "Results are added to each record as 'error_analysis' and "
                        "summarized in the summary JSON under 'error_analysis'.")

    args = p.parse_args()

    # resolve api key
    if not args.api_key:
        if args.provider == "gemini":
            args.api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        elif args.provider == "openai":
            args.api_key = os.environ.get("OPENAI_API_KEY", "")
    if not args.api_key:
        raise SystemExit(f"Missing API key for provider '{args.provider}'.")

    if args.root_dir is None:
        if not (args.input_jsonl and args.out_jsonl and args.out_summary):
            raise SystemExit(
                "Provide --root_dir (batch) OR --input_jsonl/--out_jsonl/--out_summary (single)."
            )
    return args


async def main_async(args: argparse.Namespace) -> None:
    # Build async client
    if args.provider == "gemini":
        from google import genai  # type: ignore
        async with genai.Client(api_key=args.api_key).aio as aclient:
            await _run(args, "gemini", aclient)
    elif args.provider == "openai":
        from openai import AsyncOpenAI  # type: ignore
        aclient = AsyncOpenAI(api_key=args.api_key)
        await _run(args, "openai", aclient)


async def _run(args: argparse.Namespace, provider: str, aclient: Any) -> None:
    if args.root_dir:
        jsonls   = find_jsonls(args.root_dir, args.find_name)
        if not jsonls:
            raise SystemExit(f"No '{args.find_name}' files found under {args.root_dir}")
        file_bar = tqdm(total=len(jsonls), desc="Files", dynamic_ncols=True)
        for inp in jsonls:
            out_dir     = os.path.dirname(inp)
            out_jsonl   = os.path.join(out_dir, args.out_name_jsonl)
            out_summary = os.path.join(out_dir, args.out_name_summary)
            await eval_one_jsonl(provider, aclient, args, inp, out_jsonl, out_summary)
            file_bar.update(1)
        file_bar.close()
    else:
        await eval_one_jsonl(
            provider, aclient, args,
            args.input_jsonl, args.out_jsonl, args.out_summary,
        )


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main_async(args))