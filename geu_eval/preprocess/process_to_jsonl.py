#!/usr/bin/env python3
import argparse
import glob
import hashlib
import io
import json
import os
import re
from functools import partial
from typing import Any, Dict, List, Optional

from datasets import load_dataset, load_from_disk, disable_caching
from PIL import Image


# -------------------------
# Utils
# -------------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def stable_hash(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

def safe_filename(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(s))
    return s[:200]

def to_pil(img_any) -> Image.Image:
    if img_any is None:
        raise ValueError("Image is None")

    if isinstance(img_any, Image.Image):
        return img_any.convert("RGB")

    if isinstance(img_any, (bytes, bytearray)):
        return Image.open(io.BytesIO(img_any)).convert("RGB")

    if isinstance(img_any, str) and os.path.exists(img_any):
        return Image.open(img_any).convert("RGB")

    if isinstance(img_any, dict):
        if "bytes" in img_any and img_any["bytes"] is not None:
            return Image.open(io.BytesIO(img_any["bytes"])).convert("RGB")
        if "path" in img_any and img_any["path"] is not None and os.path.exists(img_any["path"]):
            return Image.open(img_any["path"]).convert("RGB")

    raise TypeError(f"Unsupported image type: {type(img_any)}")


import base64

def b64_to_bytes(b64: str) -> bytes:
    b64 = b64.strip()
    # handle "data:image/png;base64,...."
    if b64.startswith("data:image"):
        b64 = b64.split(",", 1)[-1]
    return base64.b64decode(b64)


def resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0:
        return img
    w, h = img.size
    m = max(w, h)
    if m <= max_side:
        return img
    scale = max_side / float(m)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    return img.resize((nw, nh), Image.BICUBIC)

def save_image(im: Image.Image, path: str, fmt: str):
    ensure_dir(os.path.dirname(path))
    fmt_l = fmt.lower()
    if fmt_l in ["jpg", "jpeg"]:
        im.save(path, format="JPEG", quality=95, subsampling=0, optimize=True)
    elif fmt_l == "webp":
        im.save(path, format="WEBP", lossless=True, quality=100, method=6)
    else:
        im.save(path, format="PNG")


# -------------------------
# Dataset resolver
# -------------------------
def looks_like_saved_dataset(p: str) -> bool:
    return os.path.isdir(p) and os.path.isfile(os.path.join(p, "dataset_info.json"))

def load_from_dir_dataset(p: str, split: str):
    # HF saved dataset
    if looks_like_saved_dataset(p):
        ds = load_from_disk(p)
        return ds[split] if isinstance(ds, dict) else ds

    # JSONL / JSON / TSV (common for local benchmarks)
    candidates = [
        os.path.join(p, "data.jsonl"),
        os.path.join(p, "data.json"),
        os.path.join(p, "embspatial_bench.json"),
        os.path.join(p, "GEU_direct.json"),
        os.path.join(p, "test_questions.jsonl"),
        os.path.join(p, f"{split}.jsonl"),
        os.path.join(p, f"{split}.json"),
    ]
    # for fp in candidates:
    #     if os.path.isfile(fp):
    #         ext = os.path.splitext(fp)[1].lower()
    #         if ext == ".jsonl":
    #             return load_dataset("json", data_files=fp, split="train")
    #         if ext == ".json":
    #             return load_dataset("json", data_files=fp, split="train")

    for fp in candidates:
        if os.path.isfile(fp):
            ext = os.path.splitext(fp)[1].lower()
            if ext == ".jsonl":
                return load_dataset("json", data_files=fp, split="train")
            if ext == ".json":
                # Peek first — HF's JSON loader requires a top-level list.
                # embspatial_bench.json (and similar) are dicts keyed by sample ID.
                with open(fp, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                if isinstance(raw, list):
                    return load_dataset("json", data_files=fp, split="train")
                elif isinstance(raw, dict):
                    # Inject the key as "id" if the row doesn't already have one
                    rows = []
                    for k, v in raw.items():
                        if isinstance(v, dict):
                            if "id" not in v:
                                v = {"id": k, **v}
                            rows.append(v)
                        else:
                            rows.append({"id": k, "value": v})
                    from datasets import Dataset
                    return Dataset.from_list(rows)
                else:
                    raise ValueError(
                        f"Unexpected top-level JSON type {type(raw)} in {fp}"
                    )
                    
    # parquet folder
    patterns = [
        os.path.join(p, f"{split}*.parquet"),
        os.path.join(p, f"*{split}*.parquet"),
        os.path.join(p, "*.parquet"),
    ]
    for pat in patterns:
        files = sorted(glob.glob(pat))
        if files:
            return load_dataset("parquet", data_files=files, split="train")

    raise FileNotFoundError(f"No parquet / json / jsonl / tsv / saved dataset found in {p}")


def resolve_and_load_dataset(dataset_arg: str, data_root: Optional[str], split: str):
    if os.path.isdir(dataset_arg):
        return load_from_dir_dataset(os.path.abspath(dataset_arg), split)

    if data_root:
        cand = os.path.join(os.path.abspath(data_root), dataset_arg)
        if os.path.isdir(cand):
            return load_from_dir_dataset(cand, split)

    return load_dataset(dataset_arg, split=split)


# -------------------------
# Adapter(s)
# -------------------------
def parse_chartqapro(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    q = row.get("Question", "") or ""
    qt = row.get("Question Type", "") or ""
    a = row.get("Answer", "") or ""

    # normalize list->scalar if needed
    if isinstance(q, list):
        q = q[0] if q else ""
    if isinstance(a, list):
        a = a[0] if a else ""

    if qt == "Conversational":
        return {
            "keep": False,
            "uid": "",
            "question": "",
            "answer": "",
            "source_images_json": "[]",
            "meta_json": "{}",
            "error": "",
        }

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "qid": row.get("question_id", None),
        "question": q,
        "type": qt,
    })[:16]

    meta_obj = {
        "question_type": qt,
        "year": row.get("Year", None),
    }

    # keep raw image handle in the map function (we’ll decode there)
    return {
        "keep": True,
        "uid": uid,
        "question": q,
        "answer": a,
        "source_images_json": "[]",  # filled later
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }

def parse_charxiv(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    print(f"Parsing row with keys: {list(row.keys())}"  )
    exit()
    q = row.get("question", "") or ""
    a = row.get("answer", "") or ""

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "qid": row.get("id", None),
        "question": q,
    })[:16]

    meta_obj = {
        "source": row.get("source", None),
    }

    return {
        "keep": True,
        "uid": uid,
        "question": q,
        "answer": a,
        "source_images_json": "[]",  # filled later
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }

def parse_mathvista(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    """
    MathVista HF columns include:
      pid, question, image (string path), decoded_image (image),
      choices (list), unit, precision, answer, question_type, answer_type, metadata, query
    We'll store:
      - question: prefer `query` (includes hint + choices formatting), fallback to `question`
      - answer: `answer` as string
      - meta: keep everything else useful
    """
    pid = row.get("pid", None)

    q = row.get("query", None)
    if not q:
        q = row.get("question", "") or ""

    a = row.get("answer", "") or ""
    # normalize list->scalar if any weird cases
    if isinstance(q, list):
        q = q[0] if q else ""
    if isinstance(a, list):
        a = a[0] if a else ""

    # If no text, skip
    if not str(q).strip():
        return {
            "keep": False,
            "uid": "",
            "question": "",
            "answer": "",
            "source_images_json": "[]",
            "meta_json": "{}",
            "error": "empty_question",
        }

    # UID: stable by pid if present, else hash question + split
    uid_key = {"benchmark": benchmark, "split": split, "pid": pid, "query": q}
    uid = stable_hash(uid_key)[:16]

    choices = row.get("choices", None)
    # Some rows have null choices; keep consistent type in meta
    if choices is None:
        choices = []
    elif not isinstance(choices, list):
        choices = [str(choices)]

    meta_obj = {
        "pid": pid,
        "question_type": row.get("question_type", None),
        "answer_type": row.get("answer_type", None),
        "unit": row.get("unit", None),
        "precision": row.get("precision", None),
        "choices": choices,
        # `image` is usually a relative path like "images/1.jpg"
        "image_relpath": row.get("image", None),
        # `metadata` is a dict on HF
        "metadata": row.get("metadata", None),
    }

    return {
        "keep": True,
        "uid": uid,
        "question": str(q),
        "answer": str(a),
        "source_images_json": "[]",  # filled later in build_one()
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }


def parse_emma(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    q = row.get("question", "") or ""
    a = row.get("answer", "") or ""

    if isinstance(q, list):
        q = q[0] if q else ""
    if isinstance(a, list):
        a = a[0] if a else ""

    pid = row.get("pid", None)

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "pid": pid,
        "question": q,
    })[:16]

    meta_obj = {
        "pid": pid,
        "subject": row.get("subject", None),
        "task": row.get("task", None),
        "category": row.get("category", None),
        "source": row.get("source", None),
        "type": row.get("type", None),
        "context": row.get("context", None),
        "solution": row.get("solution", None),
        "emma_subset": row.get("emma_subset", None),  # added during merge
    }

    return {
        "keep": True,
        "uid": uid,
        "question": q,
        "answer": a,
        "source_images_json": "[]",  # filled in build_one
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }




def parse_vsi(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    q = row.get("question", "") or ""
    a = row.get("answer", "") or ""

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "qid": row.get("id", None),
        "question": q,
    })[:16]

    meta_obj = {
        "source": row.get("source", None),
    }

    return {
        "keep": True,
        "uid": uid,
        "question": q,
        "answer": a,
        "source_images_json": "[]",  # filled later
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }

def parse_erqa(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    q = row.get("question", "") or ""
    a = row.get("answer", "") or ""

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "qid": row.get("id", None),
        "question": q,
    })[:16]

    meta_obj = {
        "source": row.get("source", None),
    }

    return {
        "keep": True,
        "uid": uid,
        "question": q,
        "answer": a,
        "source_images_json": "[]",  # filled later
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }
    
def parse_robospatial(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    q = row.get("question", "") or ""
    a = row.get("answer", "") or row.get("label", "")

    # normalize list->scalar
    if isinstance(q, list):
        q = q[0] if q else ""
    if isinstance(a, list):
        a = a[0] if a else ""

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "scene_id": row.get("scene_id", None),
        "question_id": row.get("question_id", None),
        "question": q,
    })[:16]

    meta_obj = {
        "data_source": row.get("data_source", None),
        "scene_id": row.get("scene_id", None),
        "question_id": row.get("question_id", None),
        "relation": row.get("relation", None),
        "answer_options": row.get("answer_options", None),
        # objects may be dict; keep as-is (will be json-dumped)
        "objects": row.get("objects", None),
    }

    return {
        "keep": True,
        "uid": uid,
        "question": q,
        "answer": str(a),
        "source_images_json": "[]",  # filled in build_one
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }



import base64

def parse_embspatial(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    q = row.get("question", "") or ""

    # answer options: list of 4 strings
    opts = row.get("answer_options", None)
    if opts is None:
        opts = row.get("options", None)  # fallback if dataset uses different naming
    if opts is None:
        opts = []

    # answer: int index (0..3)
    ans_idx = row.get("answer", None)
    ans_text = ""
    try:
        if isinstance(ans_idx, (int,)) and 0 <= ans_idx < len(opts):
            ans_text = str(opts[ans_idx])
        else:
            ans_text = str(ans_idx) if ans_idx is not None else ""
    except Exception:
        ans_text = str(ans_idx) if ans_idx is not None else ""

    # uid (stable across reruns)
    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "data_source": row.get("data_source", None),
        "scene_id": row.get("scene_id", None),
        "question_id": row.get("question_id", None),
        "question": q,
    })[:16]

    meta_obj = {
        "data_source": row.get("data_source", None),
        "scene_id": row.get("scene_id", None),
        "question_id": row.get("question_id", None),
        "relation": row.get("relation", None),
        "answer_index": int(ans_idx) if isinstance(ans_idx, int) else ans_idx,
        "answer_options": opts,
        "objects": row.get("objects", None),
        # keep a note whether image is stored as HF Image vs base64
        "has_image": row.get("image", None) is not None,
        "has_image_base64": bool(row.get("image_base64", None)),
    }


    # If you want to skip bad rows, do it here:
    if not q:
        return {
            "keep": False,
            "uid": "",
            "question": "",
            "answer": "",
            "source_images_json": "[]",
            "meta_json": "{}",
            "error": "empty_question",
        }

    return {
        "keep": True,
        "uid": uid,
        "question": q,
        # Store *answer text* (the correct option string). This is usually what you want later.
        "answer": ans_text,
        "source_images_json": "[]",
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }


def parse_sat(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    q = row.get("question", "") or ""
    qtype = row.get("question_type", None)

    answers = row.get("answers", None)  # list of option strings
    correct = row.get("correct_answer", None)

    # normalize answers to list[str]
    if answers is None:
        answers = []
    if not isinstance(answers, list):
        answers = [str(answers)]
    answers = [str(x) for x in answers]

    # normalize correct_answer to letter if possible
    # common cases:
    #   - int index (0-based or 1-based)
    #   - string letter "A"/"B"/...
    #   - string index "0"/"1"/...
    ans_letter = ""
    try:
        if isinstance(correct, str):
            c = correct.strip()
            if len(c) == 1 and c.upper() in ["A", "B", "C", "D", "E", "F", "G", "H"]:
                ans_letter = c.upper()
            elif c.isdigit():
                idx = int(c)
                # assume 0-based first; if out of range, try 1-based
                if 0 <= idx < len(answers):
                    ans_letter = chr(ord("A") + idx)
                elif 1 <= idx <= len(answers):
                    ans_letter = chr(ord("A") + (idx - 1))
        elif isinstance(correct, (int,)):
            idx = int(correct)
            if 0 <= idx < len(answers):
                ans_letter = chr(ord("A") + idx)
            elif 1 <= idx <= len(answers):
                ans_letter = chr(ord("A") + (idx - 1))
    except Exception:
        ans_letter = ""

    # fallback: store raw correct_answer if we couldn't map
    if not ans_letter:
        ans_letter = str(correct) if correct is not None else ""

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "question": q,
        "question_type": qtype,
        "correct_answer": correct,
        "answers": answers,
    })[:16]

    meta_obj = {
        "question_type": qtype,
        "options": answers,            # keep options in meta for eval/prompt building later
        "correct_answer_raw": correct, # keep original
        "num_options": len(answers),
        "has_images": row.get("image_bytes", None) is not None,
    }

    return {
        "keep": True,
        "uid": uid,
        "question": q,
        "answer": ans_letter,  # normalized label (usually A/B/C/...)
        "source_images_json": "[]",  # filled later in build_one
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }


def parse_vstar(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    # row keys: image (rel path), text, category, question_id, label
    text = row.get("text", "") or ""
    label = row.get("label", "") or ""
    category = row.get("category", None)
    qid = row.get("question_id", None)

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "category": category,
        "question_id": qid,
        "text": text,
    })[:16]

    meta_obj = {
        "category": category,
        "question_id": qid,
        "image_relpath": row.get("image", None),
    }

    return {
        "keep": True,
        "uid": uid,
        "question": text,
        "answer": label,
        "source_images_json": "[]",  # filled later in build_one
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }


def parse_visualpuzzles(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    q = row.get("question", "") or ""
    a = row.get("answer", "") or ""

    if isinstance(q, list):
        q = q[0] if q else ""
    if isinstance(a, list):
        a = a[0] if a else ""

    # If no question, skip
    if not str(q).strip():
        return {
            "keep": False,
            "uid": "",
            "question": "",
            "answer": "",
            "source_images_json": "[]",
            "meta_json": "{}",
            "error": "empty_question",
        }

    rid = row.get("id", None)

    # options can be null or list
    options = row.get("options", None)
    if options is None:
        options = []
    elif not isinstance(options, list):
        options = [str(options)]
    else:
        options = [str(x) for x in options]

    meta_obj = {
        "id": rid,
        "category": row.get("category", None),
        "difficulty": row.get("difficulty", None),
        "options": options,  # keep for downstream prompt building if needed
    }

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "id": rid,
        "question": q,
    })[:16]

    return {
        "keep": True,
        "uid": uid,
        "question": str(q),
        "answer": str(a),
        "source_images_json": "[]",  # filled later in build_one()
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }



def parse_visualogic(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    q = row.get("question", "") or ""
    a = row.get("label", "") or ""   # VisualLogic uses "label"
    rid = row.get("id", None)

    if isinstance(q, list):
        q = q[0] if q else ""
    if isinstance(a, list):
        a = a[0] if a else ""

    img_rel = row.get("image_path", None)  # e.g., "images/00000.png"

    # must have question + image_path
    if not str(q).strip():
        return {
            "keep": False,
            "uid": "",
            "question": "",
            "answer": "",
            "source_images_json": "[]",
            "meta_json": "{}",
            "error": "empty_question",
        }
    if not img_rel:
        return {
            "keep": False,
            "uid": "",
            "question": "",
            "answer": "",
            "source_images_json": "[]",
            "meta_json": "{}",
            "error": "missing_image_path",
        }

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "id": rid,
        "image_path": img_rel,
        "question": q,
    })[:16]

    meta_obj = {
        "id": rid,
        "tag": row.get("tag", None),
        "image_path": img_rel,   # keep relative path for traceability
    }

    return {
        "keep": True,
        "uid": uid,
        "question": str(q),
        "answer": str(a),
        "source_images_json": "[]",  # filled later
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }


def parse_rover(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    prompt = row.get("prompt", "") or ""
    ans = row.get("answer", "") or ""
    rid = row.get("id", None)

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "id": rid,
        "problem_type": row.get("problem_type", None),
        "prompt": prompt,
    })[:16]

    meta_obj = {
        "id": rid,
        "problem_type": row.get("problem_type", None),
        "has_reasoning_image": row.get("reasoning_image", None) is not None,
        "has_example_image": row.get("example_image", None) is not None,
    }

    return {
        "keep": True,
        "uid": uid,
        "question": prompt,
        "answer": ans,
        "source_images_json": "[]",  # filled in build_one
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }



def parse_realunify(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    q = row.get("question", "") or ""
    a = row.get("answer", "") or ""

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "index": row.get("index", None),
        "task_type": row.get("task_type", None),
        "input_image": row.get("input_image", None),
        "question": q,
    })[:16]

    meta_obj = {
        "index": row.get("index", None),
        "task_type": row.get("task_type", None),
        "option": row.get("option", None),
        "evaluation_prompt": row.get("evaluation_prompt", None),
        "response": row.get("response", None),
        "input_image": row.get("input_image", None),
    }

    return {
        "keep": True,
        "uid": uid,
        "question": q,
        "answer": a,
        "source_images_json": "[]",  # filled later in build_one
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }


def parse_vsp(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    q = row.get("question", "") or ""
    a = row.get("answer", "") or ""

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "qid": row.get("id", None),
        "question": q,
    })[:16]

    meta_obj = {
        "source": row.get("source", None),
    }

    return {
        "keep": True,
        "uid": uid,
        "question": q,
        "answer": a,
        "source_images_json": "[]",  # filled later
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }

def parse_blink(row: Dict[str, Any], *, split: str, benchmark: str) -> Dict[str, Any]:
    q = row.get("question", "") or ""
    a = row.get("answer", "") or ""

    uid = stable_hash({
        "benchmark": benchmark,
        "split": split,
        "qid": row.get("id", None),
        "question": q,
    })[:16]

    meta_obj = {
        "source": row.get("source", None),
    }

    return {
        "keep": True,
        "uid": uid,
        "question": q,
        "answer": a,
        "source_images_json": "[]",  # filled later
        "meta_json": json.dumps(meta_obj, ensure_ascii=False, default=str),
        "error": "",
    }
    
ADAPTERS = {
    "ChartQAPro": parse_chartqapro,
    "CharXiv": parse_charxiv,
    "MathVista": parse_mathvista,
    "EMMA_CHEMISTRY": parse_emma,
    "EMMA_MATH": parse_emma,
    "EMMA_PHYSICS": parse_emma,
    "EMMA_CODING": parse_emma,
    "VSI": parse_vsi,
    "ERQA": parse_erqa,
    "RoboSpatial": parse_robospatial,
    "RoboSpatial_compatibility": parse_robospatial,
    "RoboSpatial_configuration": parse_robospatial,
    "RoboSpatial_context": parse_robospatial,
    "EmbSpatial": parse_embspatial,
    "SAT": parse_sat,
    "VSTAR": parse_vstar,
    "VisualPuzzles": parse_visualpuzzles,
    "VisualLogic": parse_visualogic,
    "Rover": parse_rover,
    "RealUnify": parse_realunify,
    "VSP": parse_vsp,
    "BLINK": parse_blink,
}


def build_one(
    row: Dict[str, Any],
    idx: int,
    *,
    benchmark: str,
    split: str,
    img_dir: str,
    max_image_side: int,
    image_format: str,
    max_images_per_sample: int,
    dataset_root: str = "",
) -> Dict[str, Any]:
    parser = ADAPTERS[benchmark]
    base = parser(row, split=split, benchmark=benchmark)

    if not base["keep"]:
        return base

    uid = base["uid"]
    uid_safe = safe_filename(uid)

    paths: List[str] = []
    try:
        imgs_raw: List[Any] = []

        if benchmark == "MathVista":
            if "decoded_image" in row and row["decoded_image"] is not None:
                imgs_raw.append(row["decoded_image"])
            elif "image" in row and row["image"] is not None:
                imgs_raw.append(row["image"])

        elif "EMMA" in benchmark:
            # multi-image fields, keep order
            for k in ["image_1", "image_2", "image_3", "image_4", "image_5"]:
                if k in row and row[k] is not None:
                    imgs_raw.append(row[k])

        elif benchmark == "VisualLogic":
            img_rel = row.get("image_path", None)
            if img_rel:
                imgs_raw.append(os.path.join(dataset_root, img_rel))
        
        elif benchmark == "EmbSpatial":
            b64 = row.get('image')
            if not b64:
                raise ValueError("EmbSpatial: missing image_base64")
            if isinstance(b64, str):
                s = b64.strip()
                if s.startswith("data:image"):
                    s = s.split(",", 1)[-1]
                imgs_raw.append(base64.b64decode(s))
            elif isinstance(b64, (bytes, bytearray)):
                imgs_raw.append(bytes(b64))
            else:
                raise TypeError(f"EmbSpatial: image_base64 unexpected type {type(b64)}")
        
        elif "RoboSpatial" in benchmark:
            # Prefer explicit HF image column if present
            if "img" in row and row["img"] is not None:
                imgs_raw.append(row["img"])
            else:
                # Some variants store base64 inside a dict or nested in objects
                b64 = row.get("image_base64", None)

                # sometimes it's nested like row["objects"]["image_base64"]
                if not b64 and isinstance(row.get("objects", None), dict):
                    b64 = row["objects"].get("image_base64", None)

                if b64:
                    if isinstance(b64, str):
                        imgs_raw.append(b64_to_bytes(b64))
                    elif isinstance(b64, dict) and "bytes" in b64 and b64["bytes"] is not None:
                        # already bytes-like container
                        imgs_raw.append(b64["bytes"])
                    else:
                        # last resort: try to stringify
                        imgs_raw.append(b64_to_bytes(str(b64)))
        
        elif benchmark == "RealUnify":
            img_rel = row.get("input_image", None)
            if img_rel:
                img_rel = str(img_rel).strip()
                # resolve relative path against dataset_root
                if dataset_root and not os.path.isabs(img_rel):
                    img_path = os.path.normpath(os.path.join(dataset_root, img_rel))
                else:
                    img_path = img_rel
                imgs_raw.append(img_path)
        
        elif benchmark == "VSTAR":
            img_rel = row.get("image", None)
            if img_rel:
                imgs_raw.append(os.path.join(dataset_root, img_rel))

        elif benchmark == "Rover":
            # inputs to the VLM
            if "image" in row and row["image"] is not None:
                imgs_raw.append(row["image"])
            if "image2" in row and row["image2"] is not None:
                imgs_raw.append(row["image2"])



            imgs_raw = imgs_raw[:max_images_per_sample]
            for j, img_any in enumerate(imgs_raw):
                im = to_pil(img_any)
                im = resize_max_side(im, max_image_side)
                fn = f"{uid_safe}__img{j:02d}.{image_format}"
                p = os.path.join(img_dir, fn)
                if not os.path.exists(p):
                    save_image(im, p, image_format)
                paths.append(p)

            base["source_images_json"] = json.dumps(paths, ensure_ascii=False)

            
            # dump auxiliary images into meta (NOT part of model input)
            meta_obj = json.loads(base.get("meta_json", "{}") or "{}")

            def dump_aux(img_any: Any, name: str) -> Optional[str]:
                if img_any is None:
                    return None
                im = to_pil(img_any)
                im = resize_max_side(im, max_image_side)
                fn = f"{uid_safe}__{name}.{image_format}"
                p = os.path.join(img_dir, fn)
                if not os.path.exists(p):
                    save_image(im, p, image_format)
                return p

            # reasoning_image / example_image -> meta
            meta_obj["reasoning_image_path"] = dump_aux(row.get("reasoning_image", None), "reasoning")
            meta_obj["example_image_path"] = dump_aux(row.get("example_image", None), "example")

            base["meta_json"] = json.dumps(meta_obj, ensure_ascii=False, default=str)
            return base

        elif benchmark == "SAT":
            # image_bytes is a LIST of images (bytes / bytearray / maybe dicts)
            imgs = row.get("image_bytes", None)
            if imgs is None:
                imgs = []
            # sometimes a single image might appear not as list; normalize
            if not isinstance(imgs, list):
                imgs = [imgs]
            imgs_raw.extend(imgs)

    
        else:
            if "image" in row and row["image"] is not None:
                imgs_raw.append(row["image"])
            # elif "image_base64" in row and row["image_base64"]:
            #     b64 = row["image_base64"]
            #     if isinstance(b64, str) and b64.startswith("data:image"):
            #         b64 = b64.split(",", 1)[-1]
            #     imgs_raw.append(base64.b64decode(b64))

        
        imgs_raw = imgs_raw[:max_images_per_sample]
        for j, img_any in enumerate(imgs_raw):
            im = to_pil(img_any)
            im = resize_max_side(im, max_image_side)
            fn = f"{uid_safe}__img{j:02d}.{image_format}"
            p = os.path.join(img_dir, fn)
            if not os.path.exists(p):
                save_image(im, p, image_format)
            paths.append(p)

        base["source_images_json"] = json.dumps(paths, ensure_ascii=False)
       
        return base

    except Exception as e:
        # if image handling fails, skip the sample entirely (no writing)
        print(f"Error processing sample idx={idx} uid={uid}: {repr(e)}")
        return {
            "keep": False,
            "uid": "",
            "question": "",
            "answer": "",
            "source_images_json": "[]",
            "meta_json": base.get("meta_json", "{}"),
            "error": f"image_dump_failed: {repr(e)}",
        }


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data_root", default="")
    ap.add_argument("--split", default="test")

    ap.add_argument("--out_root", required=True)
    ap.add_argument("--max_image_side", type=int, default=1024)
    ap.add_argument("--image_format", default="png", choices=["png", "jpg", "jpeg", "webp"])
    ap.add_argument("--max_images_per_sample", type=int, default=8)

    ap.add_argument("--limit", type=int, default=0)

    ap.add_argument("--num_proc", type=int, default=8)
    ap.add_argument("--writer_batch_size", type=int, default=64)
    ap.add_argument("--disable_hf_cache", action="store_true")
    
    # ap.add_argument("--dataset_root", default="", help="Root dir to resolve relative image paths (e.g., RealUnify repo root)")


    args = ap.parse_args()

    if args.benchmark not in ADAPTERS:
        raise ValueError(f"No adapter for benchmark={args.benchmark}. Have: {list(ADAPTERS.keys())}")

    if args.disable_hf_cache:
        disable_caching()

    ds = resolve_and_load_dataset(args.dataset, args.data_root if args.data_root else None, args.split)
    dataset_root = os.path.abspath(args.dataset) if os.path.isdir(args.dataset) else ""

    if args.limit and args.limit > 0:
        ds = ds.select(range(min(args.limit, len(ds))))

    out_dir = os.path.join(args.out_root, args.benchmark, args.split)
    img_dir = os.path.join(out_dir, "images")
    ensure_dir(out_dir)
    ensure_dir(img_dir)

    fn = partial(
        build_one,
        benchmark=args.benchmark,
        split=args.split,
        img_dir=img_dir,
        max_image_side=args.max_image_side,
        image_format=args.image_format,
        max_images_per_sample=args.max_images_per_sample,
        dataset_root=dataset_root,
    )

    # Key: remove all original columns so every shard has identical features
    ds2 = ds.map(
        fn,
        with_indices=True,
        remove_columns=ds.column_names,
        num_proc=args.num_proc if args.num_proc and args.num_proc > 1 else None,
        writer_batch_size=args.writer_batch_size,
        desc=f"preprocess ({args.num_proc} proc) {args.benchmark}:{args.split}",
    )

    # Drop skips entirely (you asked not to write them)
    ds3 = ds2.filter(
        lambda x: bool(x["keep"]),
        num_proc=args.num_proc if args.num_proc and args.num_proc > 1 else None,
        desc=f"filter keep {args.benchmark}:{args.split}",
    )

    out_jsonl = os.path.join(out_dir, "samples.jsonl")
    n = 0
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for ex in ds3:
            rec = {
                "uid": ex["uid"],
                "benchmark": args.benchmark,
                "split": args.split,
                "question": ex["question"],
                "answer": ex["answer"],
                "source_images": json.loads(ex["source_images_json"] or "[]"),
                "meta": json.loads(ex["meta_json"] or "{}"),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1

    print(f"[done] wrote={n} -> {out_jsonl}")
    print(f"[done] images -> {img_dir}")


if __name__ == "__main__":
    main()
