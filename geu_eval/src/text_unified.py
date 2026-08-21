#!/usr/bin/env python3
"""
Unified multi-GPU batched VLM inference.
Supports:
  - Local HF models: Qwen (AutoModelForVision2Seq) and GLM (Glm46VForConditionalGeneration)
  - API models: OpenAI (GPT-4o etc.), Google Gemini (google-genai SDK), Anthropic (Claude)

Resume / retry
--------------
  --resume              : skip already-done UIDs (pred non-empty, no error)
  --resume --retry_errors: also retry failed records (error non-null OR empty pred)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import logging
import os
import random
import re
import shutil
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from tqdm.auto import tqdm

from prompts import *  # noqa: F401,F403

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except AttributeError:
            pass
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _q(s: Dict[str, Any]) -> str:
    return s.get("question", "") or ""

def _meta(s: Dict[str, Any]) -> Dict[str, Any]:
    return s.get("meta", {}) or {}

def stable_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()

def _shuffled_options(options: List[Any], uid: str, task: str) -> List[Any]:
    rng = random.Random(stable_hash({"uid": uid, "task": task}))
    shuffled = options[:]
    rng.shuffle(shuffled)
    return shuffled

def prompt_chartqapro(s):
    return build_chartqapro_prompt_template(
        qtype=_meta(s).get("question_type", "") or "", question=_q(s))
def prompt_embspatial(s):
    return build_embspatial_prompt_template(
        question=_q(s), options=_meta(s).get("answer_options", []))
def prompt_emma(s):
    return build_emma_prompt_template(
        question=_q(s), options=_meta(s).get("options", []))
def prompt_erqa(s):       return _q(s)
def prompt_mathvista(s):  return _q(s)
def prompt_vstar(s):      return _q(s)
def prompt_realunify(s):
    return build_realunify_prompt_template(
        question=_q(s), option=_meta(s).get("option", []))
def prompt_robospatial(s):
    return build_robospatial_prompt_template(question=_q(s))
def prompt_rover(s):
    return build_rover_prompt_template(question=_q(s))
def prompt_sat(s):
    opts = _meta(s).get("options", []) or []
    return build_sat_prompt_template(
        question=_q(s),
        options=_shuffled_options(opts, str(s.get("uid", "")), "sat_shuffle"))
def prompt_visualogic(s):
    return build_visualogic_prompt_template(question=_q(s))
def prompt_visualpuzzles(s):
    return build_visualpuzzles_prompt_template(question=_q(s))

PROMPT_BUILDERS: Dict[str, Any] = {
    "ChartQAPro":     prompt_chartqapro,
    "EmbSpatial":     prompt_embspatial,
    "VSTAR":          prompt_vstar,
    "ROVER":          prompt_rover,
    "EMMA_CHEMISTRY": prompt_emma,
    "EMMA_MATH":      prompt_emma,
    "EMMA_PHYSICS":   prompt_emma,
    "EMMA_CODING":    prompt_emma,
    "ERQA":           prompt_erqa,
    "MathVista":      prompt_mathvista,
    "RealUnify":      prompt_realunify,
    "RoboSpatial":    prompt_robospatial,
    "SAT":            prompt_sat,
    "VisualLogic":    prompt_visualogic,
    "VisualPuzzles":  prompt_visualpuzzles,
}

def build_eval_prompt(s: Dict[str, Any]) -> str:
    fn = PROMPT_BUILDERS.get(s.get("benchmark", ""))
    return fn(s) if fn is not None else _q(s)


# ---------------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------------

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def shard_contiguous(items: List[Any], world: int, rank: int) -> List[Any]:
    per = (len(items) + world - 1) // world
    s   = rank * per
    return items[s : min(len(items), s + per)]

def merge_rank_outputs(
    out_dir: str,
    final_name: str = "outputs.all.jsonl",
    delete_shards: bool = True,
) -> str:
    merged = os.path.join(out_dir, final_name)
    shards = sorted(
        os.path.join(out_dir, fn)
        for fn in os.listdir(out_dir)
        if fn.startswith("outputs.rank") and fn.endswith(".jsonl")
    )
    tmp = merged + ".tmp"
    with open(tmp, "w", encoding="utf-8") as w:
        for sp in shards:
            with open(sp, "r", encoding="utf-8") as r:
                shutil.copyfileobj(r, w)
    os.replace(tmp, merged)
    if delete_shards:
        for sp in shards:
            try: os.remove(sp)
            except OSError: pass
    return merged

def to_pil(x) -> Image.Image:
    if isinstance(x, Image.Image):        return x.convert("RGB")
    if isinstance(x, (bytes, bytearray)): return Image.open(io.BytesIO(x)).convert("RGB")
    if isinstance(x, str):                return Image.open(x).convert("RGB")
    if isinstance(x, dict):
        if x.get("path"):                 return Image.open(x["path"]).convert("RGB")
        if x.get("bytes") is not None:    return Image.open(io.BytesIO(x["bytes"])).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(x)}")

def img_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# Resume / retry helpers
# ---------------------------------------------------------------------------

def load_done_uids(out_path: str) -> set:
    """Only counts truly successful records (no error, non-empty pred)."""
    done: set = set()
    if not os.path.exists(out_path):
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                obj = json.loads(line)
                uid = obj.get("uid")
                if uid is None: continue
                if not obj.get("error") and obj.get("pred"):
                    done.add(str(uid))
            except Exception:
                pass
    return done


def load_retry_uids(out_path: str) -> set:
    """Returns UIDs of failed/incomplete records that should be retried."""
    retry: set = set()
    if not os.path.exists(out_path):
        return retry
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                obj = json.loads(line)
                uid = obj.get("uid")
                if uid is None: continue
                # Skip successful records
                if not obj.get("error") and obj.get("pred"):
                    continue
                retry.add(str(uid))
            except Exception:
                pass
    return retry


def overwrite_uid(out_path: str, uid: str, new_rec: "OutRecord") -> None:
    """Replace the line matching uid in out_path with new_rec."""
    if not os.path.exists(out_path):
        return
    new_line = json.dumps(asdict(new_rec), ensure_ascii=False)
    lines = []
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                lines.append(line)
                continue
            try:
                obj = json.loads(stripped)
                if str(obj.get("uid", "")) == uid:
                    lines.append(new_line + "\n")
                    continue
            except Exception:
                pass
            lines.append(line)
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


# ---------------------------------------------------------------------------
# Output record
# ---------------------------------------------------------------------------

@dataclass
class OutRecord:
    uid:            str
    benchmark:      str
    split:          str
    prompt:         str
    pred:           str
    answer:         Optional[str]
    source_images:  List[str]
    meta:           Dict[str, Any]
    error:          Optional[str]
    raw_model_text: Optional[str]
    backend:        str


def _write(f, rec: OutRecord) -> None:
    f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")


# ===========================================================================
# LOCAL HF BACKEND
# ===========================================================================

def _load_local_model(args, device, torch_dtype):
    import torch
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    tok = getattr(processor, "tokenizer", None) or getattr(processor, "tokenizer_fast", None) or processor
    if hasattr(tok, "padding_side"):
        tok.padding_side = "left"

    attn_impl = "flash_attention_2" if args.flash_attn else "sdpa"
    load_kwargs = dict(trust_remote_code=True, torch_dtype=torch_dtype, attn_implementation=attn_impl)

    if args.vlm_backend == "glm":
        model_cls = None
        for name in ("Glm46VForConditionalGeneration", "Glm4vForConditionalGeneration",
                     "GLM4VForConditionalGeneration", "GlmVForConditionalGeneration"):
            import transformers as _tf
            cls = getattr(_tf, name, None)
            if cls is not None:
                model_cls = cls
                break
        if model_cls is None:
            from transformers import AutoModelForCausalLM
            model_cls = AutoModelForCausalLM
    else:
        from transformers import AutoModelForVision2Seq
        model_cls = AutoModelForVision2Seq

    model = model_cls.from_pretrained(args.model, **load_kwargs).to(device)
    model.eval()
    return processor, model


def _build_chat_prompt(processor, images: List[Image.Image], text: str) -> str:
    messages = [{"role": "user", "content":
                 [{"type": "image", "image": im} for im in images]
                 + [{"type": "text", "text": text}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _processor_call(processor, texts, images_batch, padding=True):
    import inspect
    kw = dict(text=texts, images=images_batch, return_tensors="pt", padding=padding)
    try:
        return processor(**kw)
    except TypeError as exc:
        if "unexpected keyword" not in str(exc) and "got multiple" not in str(exc):
            raise
    sig = inspect.signature(processor.__call__)
    if "vision_infos" in sig.parameters:
        ip = getattr(processor, "image_processor", None)
        vision_infos = []
        for img_list in images_batch:
            vi = None
            if ip is not None:
                try:
                    out = ip(img_list, return_tensors="pt")
                    vi = out.get("vision_infos") if isinstance(out, dict) else None
                except Exception:
                    pass
            vision_infos.append(vi)
        return processor(**kw, vision_infos=vision_infos)
    raise RuntimeError("processor_call: no compatible signature found.")


def _decode_generated(processor, output_ids, input_ids):
    prompt_len = input_ids.shape[1]
    gen_ids    = output_ids[:, prompt_len:]
    tok = (getattr(processor, "tokenizer", None)
           or getattr(processor, "tokenizer_fast", None)
           or processor)
    if hasattr(tok, "batch_decode"):
        return tok.batch_decode(gen_ids, skip_special_tokens=True,
                                clean_up_tokenization_spaces=False)
    return [tok.decode(row, skip_special_tokens=True) for row in gen_ids]


def run_local(args) -> None:
    import torch
    from accelerate import Accelerator

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    accelerator = Accelerator()
    rank   = accelerator.process_index
    world  = accelerator.num_processes
    device = accelerator.device

    set_global_seed(args.seed + rank)

    ensure_dir(args.out_dir)
    out_path = os.path.join(args.out_dir, f"outputs.rank{rank}.jsonl")
    all_path = os.path.join(args.out_dir, "outputs.all.jsonl")

    # done_uids: union of rank shard + all.jsonl (handles crash-during-retry)
    done_uids: set = set()
    if args.resume:
        for path in [out_path, all_path]:
            if os.path.exists(path):
                done_uids |= load_done_uids(path)

    retry_uids: set = set()
    if args.resume and args.retry_errors:
        src = all_path if os.path.exists(all_path) else out_path
        if os.path.exists(src):
            retry_uids = load_retry_uids(src)
            if retry_uids:
                print(f"[rank{rank}] retry_errors: {len(retry_uids)} UIDs to retry")

    if done_uids:
        print(f"[rank{rank}] resume: {len(done_uids)} done UIDs")

    all_samples = load_jsonl(args.input_jsonl)
    if args.limit > 0:
        all_samples = all_samples[:args.limit]
        print(f"[rank{rank}] --limit {args.limit}: using {len(all_samples)} samples")
    shard = shard_contiguous(all_samples, world=world, rank=rank)
    print(f"[rank{rank}] total={len(all_samples)} shard={len(shard)} world={world}")

    torch_dtype = (torch.bfloat16 if (torch.cuda.is_available() and args.dtype == "bf16")
                   else torch.float16)
    processor, model = _load_local_model(args, device, torch_dtype)

    do_sample = args.temperature > 0
    gen_kwargs: Dict[str, Any] = dict(max_new_tokens=args.max_tokens, do_sample=do_sample, use_cache=True)
    if do_sample:
        gen_kwargs["temperature"] = args.temperature
        gen_kwargs["top_p"]       = args.top_p

    n_written = n_skipped = 0
    buf: List[Dict[str, Any]] = []

    pbar = tqdm(total=len(shard), desc=f"[rank{rank}] local",
                disable=not accelerator.is_local_main_process, dynamic_ncols=True)

    def fix_small_image(img: Image.Image, min_side: int = 28) -> Image.Image:
        img = img.convert("RGB")
        w, h = img.size
        if w >= min_side and h >= min_side:
            return img
        scale = max(min_side / w, min_side / h)
        return img.resize((max(min_side, int(round(w * scale))),
                           max(min_side, int(round(h * scale)))), Image.BICUBIC)

    def flush_batch(batch: List[Dict[str, Any]], f) -> None:
        nonlocal n_written
        prompts:      List[str]               = []
        images_batch: List[List[Image.Image]] = []
        ok_items:     List[Dict[str, Any]]    = []

        for s in batch:
            uid = str(s.get("uid", ""))
            img_paths = (s.get("source_images", []) or [])[:args.max_images]
            try:
                imgs = [fix_small_image(to_pil(p)) if args.vlm_backend == "glm"
                        else to_pil(p) for p in img_paths]
            except Exception as exc:
                rec = OutRecord(uid=uid, benchmark=str(s.get("benchmark", "")),
                                split=str(s.get("split", "")), prompt="", pred="",
                                answer=s.get("answer"), source_images=img_paths,
                                meta=s.get("meta", {}) or {}, backend="local",
                                error=f"image_load_failed: {repr(exc)}", raw_model_text=None)
                if uid in retry_uids:
                    src = all_path if os.path.exists(all_path) else out_path
                    overwrite_uid(src, uid, rec)
                else:
                    _write(f, rec)
                n_written += 1
                continue
            prompts.append(_build_chat_prompt(processor, imgs,
                           build_eval_prompt(s) + "\n\nReturn only the final answer."))
            images_batch.append(imgs)
            ok_items.append(s)

        if not ok_items:
            return

        inputs = _processor_call(processor, prompts, images_batch, padding=True)
        inputs.pop("token_type_ids", None)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        try:
            with torch.no_grad():
                output_ids = model.generate(**inputs, **gen_kwargs)
            decoded = _decode_generated(processor, output_ids, inputs["input_ids"])
        except Exception as exc:
            err = f"generate_failed: {repr(exc)}"
            for s in ok_items:
                uid = str(s.get("uid", ""))
                rec = OutRecord(uid=uid, benchmark=str(s.get("benchmark", "")),
                                split=str(s.get("split", "")), prompt=build_eval_prompt(s),
                                pred="", answer=s.get("answer"),
                                source_images=s.get("source_images", []) or [],
                                meta=s.get("meta", {}) or {}, backend="local",
                                error=err, raw_model_text=None)
                if uid in retry_uids:
                    src = all_path if os.path.exists(all_path) else out_path
                    overwrite_uid(src, uid, rec)
                else:
                    _write(f, rec)
                n_written += 1
            return

        for s, raw in zip(ok_items, decoded):
            uid = str(s.get("uid", ""))
            rec = OutRecord(uid=uid, benchmark=str(s.get("benchmark", "")),
                            split=str(s.get("split", "")), prompt=build_eval_prompt(s),
                            pred=(raw or "").strip(), answer=s.get("answer"),
                            source_images=s.get("source_images", []) or [],
                            meta=s.get("meta", {}) or {}, backend="local",
                            error=None, raw_model_text=raw)
            if uid in retry_uids:
                src = all_path if os.path.exists(all_path) else out_path
                overwrite_uid(src, uid, rec)
            else:
                _write(f, rec)
            n_written += 1

    with open(out_path, "a", encoding="utf-8") as f:
        for s in shard:
            pbar.update(1)
            uid = str(s.get("uid", ""))
            is_retry = uid in retry_uids
            if args.resume and uid in done_uids and not is_retry:
                n_skipped += 1
                pbar.set_postfix(wrote=n_written, skipped=n_skipped)
                continue
            buf.append(s)
            if len(buf) >= args.batch_size:
                flush_batch(buf, f)
                f.flush()
                buf = []
            pbar.set_postfix(wrote=n_written, skipped=n_skipped, buf=len(buf))
        if buf:
            flush_batch(buf, f)
            f.flush()

    pbar.close()
    print(f"[rank{rank}] wrote={n_written} skipped={n_skipped} out={out_path}")

    if accelerator.is_main_process:
        expected = [os.path.join(args.out_dir, f"outputs.rank{r}.jsonl") for r in range(world)]
        wait_secs, max_wait, waited = 5, 300, 0
        while True:
            missing = [p for p in expected if not os.path.exists(p)]
            if not missing:
                break
            if waited >= max_wait:
                print(f"[rank0] WARNING: timed out waiting for shards: {missing}")
                break
            print(f"[rank0] waiting for {len(missing)} shard(s)... ({waited}s)")
            time.sleep(wait_secs)
            waited += wait_secs
        merged = merge_rank_outputs(args.out_dir, delete_shards=args.delete_shards)
        print(f"[done] merged → {merged}")


# ===========================================================================
# API BACKEND  (OpenAI / Gemini / Anthropic)
# ===========================================================================

PROVIDER_DEFAULTS: Dict[str, Dict[str, int]] = {
    "openai":    {"rpm": 500, "concurrency": 50},
    "gemini":    {"rpm": 800, "concurrency": 16},
    "anthropic": {"rpm":  50, "concurrency": 20},
}


class TokenBucket:
    """Async token bucket for rate limiting."""
    def __init__(self, rpm: int) -> None:
        self._rate      = rpm / 60.0
        self._capacity  = max(rpm, 1)
        self._tokens    = float(self._capacity)
        self._last_fill = time.monotonic()
        self._lock      = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now   = time.monotonic()
                self._tokens = min(self._capacity,
                                   self._tokens + (now - self._last_fill) * self._rate)
                self._last_fill = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait = (1.0 - self._tokens) / self._rate
            await asyncio.sleep(wait)


async def _retry(coro_fn, max_retries: int = 6, base_delay: float = 1.0):
    for attempt in range(max_retries + 1):
        try:
            return await coro_fn()
        except Exception as exc:
            msg = str(exc).lower()
            retryable = any(x in msg for x in
                            ("429", "rate", "quota", "503", "502", "overloaded", "timeout"))
            if not retryable or attempt == max_retries:
                raise
            delay = min(base_delay * (2 ** attempt), 15.0)
            logger.warning(f"Retryable error (attempt {attempt+1}): {exc!r} — sleeping {delay:.1f}s")
            await asyncio.sleep(delay)


# ── OpenAI ────────────────────────────────────────────────────────────────

async def _call_openai(client, model: str, prompt: str, imgs: List[Image.Image],
                       max_tokens: int, temperature: float) -> str:
    content: List[Dict] = []
    for img in imgs:
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_to_b64(img)}"}})
    content.append({"type": "text", "text": prompt})

    async def _do():
        resp = await client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": content}],
            max_tokens=max_tokens, temperature=temperature)
        return resp.choices[0].message.content or ""

    return await _retry(_do)


# ── Gemini (google-genai SDK) ─────────────────────────────────────────────

async def _call_gemini(client, model: str, prompt: str, imgs: List[Image.Image],
                       max_tokens: int, temperature: float) -> str:
    """
    Uses google-genai SDK (same as interleave_unified).
    client is a genai.Client instance.
    """
    from google.genai import types as _gt  # type: ignore

    parts: List[Any] = []
    for img in imgs:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        parts.append(_gt.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"))
    parts.append(prompt)

    config = _gt.GenerateContentConfig(
        max_output_tokens=max_tokens,
        temperature=temperature,
    )

    async def _do():
        loop = asyncio.get_event_loop()
        resp = await loop.run_in_executor(
            None,
            lambda: client.models.generate_content(
                model=model, contents=parts, config=config)
        )
        return resp.text or ""

    return await _retry(_do)


# ── Anthropic ─────────────────────────────────────────────────────────────

async def _call_anthropic(client, model: str, prompt: str, imgs: List[Image.Image],
                          max_tokens: int, temperature: float) -> str:
    content: List[Dict] = []
    for img in imgs:
        content.append({"type": "image", "source": {
            "type": "base64", "media_type": "image/png", "data": img_to_b64(img)}})
    content.append({"type": "text", "text": prompt})

    async def _do():
        resp = await client.messages.create(
            model=model, max_tokens=max_tokens, temperature=temperature,
            messages=[{"role": "user", "content": content}])
        return resp.content[0].text or ""

    return await _retry(_do)


# ── Dispatcher ────────────────────────────────────────────────────────────

async def _process_one(
    s: Dict[str, Any],
    args,
    provider:  str,
    client:    Any,
    bucket:    TokenBucket,
    semaphore: asyncio.Semaphore,
) -> OutRecord:
    uid    = str(s.get("uid", ""))
    prompt = build_eval_prompt(s) + "\n\nReturn only the final answer."
    img_paths = (s.get("source_images", []) or [])[:args.max_images]

    try:
        imgs = [to_pil(p) for p in img_paths]
    except Exception as exc:
        return OutRecord(uid=uid, benchmark=str(s.get("benchmark", "")),
                         split=str(s.get("split", "")), prompt=prompt, pred="",
                         answer=s.get("answer"), source_images=img_paths,
                         meta=s.get("meta", {}) or {}, backend=provider,
                         error=f"image_load_failed: {repr(exc)}", raw_model_text=None)

    await bucket.acquire()
    async with semaphore:
        try:
            if provider == "openai":
                raw = await _call_openai(client, args.model, prompt, imgs,
                                         args.max_tokens, args.temperature)
            elif provider == "gemini":
                raw = await _call_gemini(client, args.model, prompt, imgs,
                                         args.max_tokens, args.temperature)
            elif provider == "anthropic":
                raw = await _call_anthropic(client, args.model, prompt, imgs,
                                             args.max_tokens, args.temperature)
            else:
                raise ValueError(f"Unknown provider: {provider}")

            return OutRecord(uid=uid, benchmark=str(s.get("benchmark", "")),
                             split=str(s.get("split", "")), prompt=prompt,
                             pred=(raw or "").strip(), answer=s.get("answer"),
                             source_images=img_paths, meta=s.get("meta", {}) or {},
                             backend=provider, error=None, raw_model_text=raw)
        except Exception as exc:
            return OutRecord(uid=uid, benchmark=str(s.get("benchmark", "")),
                             split=str(s.get("split", "")), prompt=prompt, pred="",
                             answer=s.get("answer"), source_images=img_paths,
                             meta=s.get("meta", {}) or {}, backend=provider,
                             error=f"api_failed: {repr(exc)}", raw_model_text=None)


async def _run_api_async(args, samples: List[Dict[str, Any]],
                         done_uids: set, retry_uids: set,
                         out_path: str, all_path: str) -> Tuple[int, int]:
    provider = args.provider
    defaults    = PROVIDER_DEFAULTS.get(provider, {"rpm": 30, "concurrency": 10})
    rpm         = args.api_rpm         if args.api_rpm         > 0 else defaults["rpm"]
    concurrency = args.api_concurrency if args.api_concurrency > 0 else defaults["concurrency"]
    bucket    = TokenBucket(rpm)
    semaphore = asyncio.Semaphore(concurrency)

    print(f"[api/{provider}] model={args.model}  RPM={rpm}  concurrency={concurrency}")

    # Build client
    if provider == "openai":
        from openai import AsyncOpenAI  # type: ignore
        client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    elif provider == "gemini":
        from google import genai  # type: ignore
        api_key = (args.gemini_api_key
                   or os.environ.get("VLM_GEMINI_API_KEY", "")
                   or os.environ.get("GEMINI_API_KEY", "")
                   or os.environ.get("GOOGLE_API_KEY", "")
                   or None)
        client = genai.Client(api_key=api_key)
    elif provider == "anthropic":
        from anthropic import AsyncAnthropic  # type: ignore
        client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    else:
        raise ValueError(f"Unknown provider: {provider}")

    # Which samples to process: retry_uids always run, done_uids skip, rest run normally
    todo     = [s for s in samples
                if str(s.get("uid", "")) in retry_uids
                or str(s.get("uid", "")) not in done_uids]
    n_skipped = len(samples) - len(todo)

    if retry_uids:
        n_retry_in_todo = sum(1 for s in todo if str(s.get("uid", "")) in retry_uids)
        print(f"[api/{provider}] todo={len(todo)} (retry={n_retry_in_todo} new={len(todo)-n_retry_in_todo})")

    n_written = 0
    pbar = tqdm(total=len(todo), desc=f"[api/{provider}]", dynamic_ncols=True)

    tasks = [_process_one(s, args, provider, client, bucket, semaphore) for s in todo]

    with open(out_path, "a", encoding="utf-8") as f:
        for coro in asyncio.as_completed(tasks):
            rec = await coro
            uid = rec.uid
            if uid in retry_uids:
                # Overwrite existing record in all.jsonl (or rank0 if all doesn't exist)
                src = all_path if os.path.exists(all_path) else out_path
                overwrite_uid(src, uid, rec)
            else:
                _write(f, rec)
            n_written += 1
            pbar.update(1)

    pbar.close()
    return n_written, n_skipped


def run_api(args) -> None:
    ensure_dir(args.out_dir)
    out_path = os.path.join(args.out_dir, "outputs.rank0.jsonl")
    all_path = os.path.join(args.out_dir, "outputs.all.jsonl")

    # done_uids: union of rank0 + all.jsonl
    done_uids: set = set()
    if args.resume:
        for path in [out_path, all_path]:
            if os.path.exists(path):
                done_uids |= load_done_uids(path)

    retry_uids: set = set()
    if args.resume and args.retry_errors:
        src = all_path if os.path.exists(all_path) else out_path
        if os.path.exists(src):
            retry_uids = load_retry_uids(src)
            if retry_uids:
                print(f"[api] retry_errors: {len(retry_uids)} UIDs to retry")

    samples = load_jsonl(args.input_jsonl)
    if args.limit > 0:
        samples = samples[:args.limit]
        print(f"[api] --limit {args.limit}: using {len(samples)} samples")
    print(f"[api] total={len(samples)} done={len(done_uids)}")

    n_written, n_skipped = asyncio.run(
        _run_api_async(args, samples, done_uids, retry_uids, out_path, all_path)
    )

    merged = merge_rank_outputs(args.out_dir, delete_shards=args.delete_shards)
    print(f"[done] wrote={n_written} skipped={n_skipped} merged={merged}")


# ===========================================================================
# CLI
# ===========================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Unified VLM inference: local HF (Qwen/GLM) or API (OpenAI/Gemini/Anthropic)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── routing ──────────────────────────────────────────────────────────
    ap.add_argument("--backend", required=True, choices=["local", "api"])

    # ── shared ───────────────────────────────────────────────────────────
    ap.add_argument("--model",         required=True)
    ap.add_argument("--input_jsonl",   required=True)
    ap.add_argument("--out_dir",       required=True)
    ap.add_argument("--max_images",    type=int,   default=8)
    ap.add_argument("--max_tokens",    type=int,   default=512)
    ap.add_argument("--temperature",   type=float, default=0.0)
    ap.add_argument("--top_p",         type=float, default=1.0)
    ap.add_argument("--resume",        action="store_true")
    ap.add_argument("--retry_errors",  action="store_true",
                    help="When resuming, also retry failed records (error non-null or empty pred).")
    ap.add_argument("--delete_shards", action="store_true")
    ap.add_argument("--seed",          type=int,   default=42)
    ap.add_argument("--limit",         type=int,   default=0,
                    help="If >0, truncate dataset to this many samples. "
                         "Use for quick smoke-tests, e.g. --limit 3.")

    # ── local-only ───────────────────────────────────────────────────────
    local = ap.add_argument_group("local backend")
    local.add_argument("--vlm_backend", choices=["qwen", "glm"], default="qwen")
    local.add_argument("--dtype",       choices=["bf16", "fp16"], default="bf16")
    local.add_argument("--batch_size",  type=int, default=4)
    local.add_argument("--flash_attn",  action="store_true")

    # ── api-only ─────────────────────────────────────────────────────────
    api = ap.add_argument_group("api backend")
    api.add_argument("--provider",       choices=["openai", "gemini", "anthropic"])
    api.add_argument("--api_rpm",        type=int, default=0,
                     help="Requests per minute override (0 = use provider default)")
    api.add_argument("--api_concurrency",type=int, default=0,
                     help="Max concurrent requests (0 = use provider default)")
    api.add_argument("--gemini_api_key", type=str, default="",
                     help="Gemini API key. If empty uses VLM_GEMINI_API_KEY / "
                          "GEMINI_API_KEY / GOOGLE_API_KEY env vars.")

    args = ap.parse_args()

    if args.backend == "api" and not args.provider:
        ap.error("--provider is required when --backend=api")

    if args.backend == "local":
        run_local(args)
    else:
        run_api(args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()