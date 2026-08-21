#!/usr/bin/env python3
"""
rerun_stage3.py  —  Re-run only the final answer turn (Turn 2) from an
existing interleave outputs.all.jsonl.

Reads gen_hint + output_image from prior run, rebuilds the final prompt
with hint context, and calls the Gemini VLM API.  Writes a new jsonl with
updated pred / raw_model_text fields (all other fields preserved).

Usage
-----
# Smoke-test (3 samples):
python rerun_stage3.py \
    --input_jsonl  runs_new/interleave/gemini_flash_nanabana/chartqapro/outputs.all.jsonl \
    --out_jsonl    runs_new/interleave/gemini_flash_nanabana/chartqapro/outputs.stage3v2.jsonl \
    --limit 3

# Full run:
python rerun_stage3.py \
    --input_jsonl  runs_new/interleave/gemini_flash_nanabana/chartqapro/outputs.all.jsonl \
    --out_jsonl    runs_new/interleave/gemini_flash_nanabana/chartqapro/outputs.stage3v2.jsonl
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# HELPER_POLICY (same as interleave_unified.py)
# ---------------------------------------------------------------------------
HELPER_POLICY = (
    "You will see (A) the ORIGINAL input image(s) and (B) an OPTIONAL GENERATED helper image.\n"
    "Answer using evidence from all provided image(s).\n"
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_done_uids(path: str) -> set:
    """Resume: collect (uid, sample_idx) pairs already written."""
    done: set = set()
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                uid  = obj.get("uid")
                sidx = obj.get("sample_idx", 0)
                if uid is not None:
                    done.add((str(uid), int(sidx)))
            except Exception:
                pass
    return done


def to_pil(path: str) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def _img_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    import base64 as _b64
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return _b64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# Token bucket rate limiter
# ---------------------------------------------------------------------------

class _TokenBucket:
    def __init__(self, rate_per_sec: float, burst: int) -> None:
        self._rate     = max(float(rate_per_sec), 0.0)
        self._capacity = max(int(burst), 1)
        self._tokens   = float(self._capacity)
        self._updated  = time.monotonic()
        self._lock     = threading.Lock()

    def acquire(self) -> None:
        if self._rate <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(
                    self._capacity,
                    self._tokens + (now - self._updated) * self._rate,
                )
                self._updated = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
            time.sleep(0.01)


# ---------------------------------------------------------------------------
# Gemini VLM call
# ---------------------------------------------------------------------------

_tl = threading.local()


def _get_genai_client(api_key: Optional[str], use_vertex: bool = False):
    try:
        from google import genai  # type: ignore
    except ImportError:
        raise ImportError("pip install google-genai")
    if not hasattr(_tl, "genai_clients"):
        _tl.genai_clients = {}
    cache_key = (api_key, use_vertex)
    if cache_key not in _tl.genai_clients:
        if use_vertex:
            _tl.genai_clients[cache_key] = (
                genai.Client(api_key=api_key, http_options={"api_version": "v1"}, vertexai=True)
                if api_key else
                genai.Client(http_options={"api_version": "v1"}, vertexai=True)
            )
        else:
            _tl.genai_clients[cache_key] = (
                genai.Client(api_key=api_key) if api_key else genai.Client()
            )
    return _tl.genai_clients[cache_key]


def _call_gemini_vlm(
    model:       str,
    api_key:     Optional[str],
    images:      List[Image.Image],
    text:        str,
    max_tokens:  int,
    temperature: float,
    use_vertex:  bool = False,
) -> str:
    from google.genai import types as _gt  # type: ignore
    client = _get_genai_client(api_key, use_vertex)
    parts: List[Any] = []
    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        parts.append(_gt.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"))
    parts.append(text)
    resp = client.models.generate_content(
        model=model,
        contents=parts,
        config=_gt.GenerateContentConfig(
            max_output_tokens=max_tokens,
            temperature=temperature,
        ),
    )
    return resp.text or ""


# ---------------------------------------------------------------------------
# Batch VLM API runner
# ---------------------------------------------------------------------------

def _vlm_api_batch(
    jobs:        List[Dict[str, Any]],   # {idx, images, text}
    model:       str,
    api_key:     Optional[str],
    max_tokens:  int,
    temperature: float,
    concurrency: int,
    rpm:         float,
    retries:     int,
    use_vertex:  bool = False,
) -> Dict[int, Dict[str, Any]]:
    limiter = _TokenBucket(rate_per_sec=rpm / 60.0, burst=max(1, concurrency))
    results: Dict[int, Dict[str, Any]] = {}

    def _one(job: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        idx = job["idx"]
        limiter.acquire()
        last_err: Optional[str] = None
        for attempt in range(max(1, retries)):
            try:
                text = _call_gemini_vlm(
                    model=model, api_key=api_key,
                    images=job["images"], text=job["text"],
                    max_tokens=max_tokens, temperature=temperature,
                    use_vertex=use_vertex,
                )
                return idx, {"text": text, "error": None}
            except Exception as exc:
                last_err = repr(exc)
                msg = str(exc).lower()
                retryable = any(
                    x in msg for x in
                    ("429", "rate", "quota", "503", "502", "overloaded", "timeout")
                )
                if not retryable or attempt == retries - 1:
                    break
                wait = min(10.0, (2 ** attempt) + random.random() * 0.25)
                logger.warning(f"[vlm] idx={idx} retry in {wait:.1f}s: {last_err[:80]}")
                time.sleep(wait)
        return idx, {"text": "", "error": f"vlm_failed: {last_err}"}

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for fut in as_completed([pool.submit(_one, j) for j in jobs]):
            k, v = fut.result()
            results[k] = v
    return results


# ---------------------------------------------------------------------------
# Build final prompt (Turn 2)
# ---------------------------------------------------------------------------

def build_final_prompt(eval_prompt: str, gen_hint: str, has_helper: bool) -> str:
    """
    Reconstruct the Turn-2 prompt, now including gen_hint context when
    a helper image is present.
    """
    if has_helper:
        hint_ctx = f"The helper image (B) was generated to assist with: \"{gen_hint}\"\n\n"
        return (
            HELPER_POLICY
            + hint_ctx
            + eval_prompt
            + "\n\n"
            + "\nReturn only the final answer."
        )
    else:
        return eval_prompt + "\n\nReturn only the final answer."


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Re-run Stage 3 (final answer) only, adding gen_hint context.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--input_jsonl",  required=True,
                    help="outputs.all.jsonl from a prior interleave run")
    ap.add_argument("--out_jsonl",    required=True,
                    help="Output path for the updated records")

    # Gemini VLM
    ap.add_argument("--vlm_model",       default="gemini-3-flash-preview")
    ap.add_argument("--vlm_api_key",     default="",
                    help="If empty uses VLM_GEMINI_API_KEY env var then GOOGLE_API_KEY")
    ap.add_argument("--vlm_concurrency", type=int,   default=32)
    ap.add_argument("--vlm_rpm",         type=float, default=1800.0)
    ap.add_argument("--vlm_retries",     type=int,   default=4)
    ap.add_argument("--max_tokens",      type=int,   default=8192)
    ap.add_argument("--temperature",     type=float, default=0.1)
    ap.add_argument("--use_vertex",      action="store_true",
                    help="Route through Vertex AI endpoint")

    # Control
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--resume",     action="store_true",
                    help="Skip (uid, sample_idx) pairs already present in out_jsonl")
    ap.add_argument("--limit",      type=int, default=0,
                    help="Truncate input to this many records (smoke-test)")
    args = ap.parse_args()

    api_key = (
        args.vlm_api_key
        or os.environ.get("VLM_GEMINI_API_KEY", "")
        or os.environ.get("GOOGLE_API_KEY", "")
        or None
    )

    records = load_jsonl(args.input_jsonl)
    if args.limit > 0:
        records = records[: args.limit]
        print(f"--limit {args.limit}: using {len(records)} records")
    print(f"Loaded {len(records)} records from {args.input_jsonl}")

    done_pairs: set = set()
    if args.resume:
        done_pairs = load_done_uids(args.out_jsonl)
        print(f"Resume: {len(done_pairs)} already done")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)

    n_written = n_skipped = n_err = 0

    # Dataset name for display (last two path components of out_jsonl)
    parts   = os.path.normpath(args.out_jsonl).split(os.sep)
    ds_name = "/".join(parts[-2:]) if len(parts) >= 2 else args.out_jsonl

    pbar = tqdm(total=len(records), desc=ds_name, dynamic_ncols=True, unit="rec")

    with open(args.out_jsonl, "a", encoding="utf-8") as out_f:

        # Process in batches
        for batch_start in range(0, len(records), args.batch_size):
            batch = records[batch_start : batch_start + args.batch_size]

            # Filter already-done
            pending = []
            for rec in batch:
                uid  = str(rec.get("uid", ""))
                sidx = int(rec.get("sample_idx", 0))
                if args.resume and (uid, sidx) in done_pairs:
                    n_skipped += 1
                    pbar.update(1)
                    pbar.set_postfix(wrote=n_written, skip=n_skipped, err=n_err)
                    continue
                pending.append(rec)

            if not pending:
                continue

            # Build API jobs
            jobs: List[Dict[str, Any]] = []
            skipped_no_src: List[int]  = []   # indices in pending with no source images

            for j_idx, rec in enumerate(pending):
                src_images  = rec.get("source_images", []) or []
                output_img  = rec.get("output_image")
                gen_hint    = rec.get("gen_hint", "") or ""
                eval_prompt = rec.get("eval_prompt", "") or ""

                # Load source images
                pil_imgs: List[Image.Image] = []
                for p in src_images:
                    if p and os.path.exists(str(p)):
                        img = to_pil(str(p))
                        if img:
                            pil_imgs.append(img)

                if not pil_imgs:
                    skipped_no_src.append(j_idx)
                    continue

                # Load helper image if available
                helper_pil: Optional[Image.Image] = None
                if output_img and os.path.exists(str(output_img)):
                    helper_pil = to_pil(str(output_img))

                has_helper = helper_pil is not None
                all_imgs   = pil_imgs + ([helper_pil] if has_helper else [])
                text       = build_final_prompt(eval_prompt, gen_hint, has_helper)

                jobs.append({
                    "idx":        j_idx,
                    "images":     all_imgs,
                    "text":       text,
                    "has_helper": has_helper,
                })

            # Write records with no source images immediately (preserve error)
            for j_idx in skipped_no_src:
                rec = pending[j_idx]
                updated = dict(rec)
                updated["error"] = rec.get("error") or "missing_all_source_images_stage3"
                out_f.write(json.dumps(updated, ensure_ascii=False) + "\n")
                n_written += 1
                pbar.update(1)
                pbar.set_postfix(wrote=n_written, skip=n_skipped, err=n_err)

            if not jobs:
                continue

            # Call Gemini VLM
            api_results = _vlm_api_batch(
                jobs=jobs,
                model=args.vlm_model,
                api_key=api_key,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                concurrency=args.vlm_concurrency,
                rpm=args.vlm_rpm,
                retries=args.vlm_retries,
                use_vertex=args.use_vertex,
            )

            # Write results
            for job in jobs:
                j_idx = job["idx"]
                rec   = pending[j_idx]
                r     = api_results.get(j_idx, {"text": "", "error": "missing_result"})

                updated = dict(rec)
                if r["error"]:
                    updated["error"]           = r["error"]
                    updated["pred"]            = ""
                    updated["raw_model_text"]  = None
                    n_err += 1
                else:
                    updated["pred"]            = (r["text"] or "").strip()
                    updated["raw_model_text"]  = r["text"]
                    # Clear prior error if re-run succeeded
                    if updated.get("error") in (
                        "empty_final_output", None,
                        "vlm_api_failed", "vlm_api_missing_result",
                    ):
                        updated["error"] = None

                out_f.write(json.dumps(updated, ensure_ascii=False) + "\n")
                n_written += 1
                pbar.update(1)
                pbar.set_postfix(wrote=n_written, skip=n_skipped, err=n_err)

            out_f.flush()

    pbar.close()
    print(f"\nDone. wrote={n_written} skipped={n_skipped} errors={n_err}")
    print(f"Output -> {args.out_jsonl}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()