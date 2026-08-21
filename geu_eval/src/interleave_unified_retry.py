#!/usr/bin/env python3
"""
Unified interleaved (2-turn) VLM + Img2Img pipeline.
Supports Qwen (AutoModelForVision2Seq) and GLM (Glm46V / AutoModelForCausalLM) backends.
Batched + multi-GPU via accelerate.  All fixes from infer_unified.py applied.

Pipeline
--------
Turn 1  — planner VLM sees ALL source images + question → gen_hint
Tool    — diffusion model (SD3.5 or FLUX Kontext) edits FIRST source image → helper image
Turn 2  — final VLM sees ALL source images + optional helper image → answer

Multi-image note
----------------
When multiple source images are present the generator always uses only the FIRST
image as init; the planner prompt makes this constraint explicit so the VLM can
craft an appropriate edit instruction.

Seed contract
-------------
Global RNG (torch / numpy / random / cuDNN) is set via set_global_seed(seed + rank).
Every diffusion call is seeded as:
    seed = (args.seed_base + stable_int_seed(f"{uid}::s{sidx}")) % SEED_MOD
This guarantees:
  - full reproducibility: same uid+sidx → same image regardless of batch order
  - no integer overflow into torch.Generator's valid range
  - per-sample option shuffles are content-derived (stable_hash), unaffected by
    global seed or resume state

Flash Attention
---------------
Pass --flash_attn to use flash_attention_2 on the VLM.
Without it, falls back to sdpa (PyTorch >= 2.0 built-in, faster than eager).

Input jsonl
-----------
{
  "uid":           "...",
  "benchmark":     "...",
  "split":         "...",
  "question":      "...",
  "answer":        "...",       # optional ground truth
  "source_images": ["..."],     # local image paths
  "meta":          {...}
}

Outputs (per-rank)  : out_dir/outputs.rank{rank}.jsonl
Merged              : out_dir/outputs.all.jsonl
Helper images       : out_dir/images/{uid}__s{sample_idx:02d}.png
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import io
import json
import logging
import os
import random
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from accelerate import Accelerator
from diffusers import FluxKontextPipeline, StableDiffusion3Img2ImgPipeline
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoModelForVision2Seq, AutoProcessor

from prompts import *  # noqa: F401,F403

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED_MOD: int = 2**31 - 1  # stay within 32-bit signed for torch.Generator safety

# Planner prompt for LOCAL generators (SD3.5 / FLUX):
# tool can only edit the FIRST image as init, so the hint must describe
# how to transform that one image.
PLANNER_INSTRUCTION_LOCAL = (
    "You will be given a question and one or more input images. Do NOT answer the question yet.\n"
    "An external tool can generate ONE helper image, but it can ONLY take the FIRST image as the init image.\n"
    "So your instruction must describe how to edit the FIRST image into a helper image.\n"
    "If there are multiple images, you may use them as reference, but the helper must be generated from the FIRST image.\n"
    "Write a SHORT instruction for generating the helper image.\n"
    "Return ONLY the instruction text.\n\n"
)

# Planner prompt for API generators (Gemini imagen / nano-banana etc.):
# tool receives ALL original images as input context, so the hint can be
# more flexible — annotate, zoom, simplify, redraw, combine, etc.
PLANNER_INSTRUCTION_API = (
    "You will be given a question and one or more input images. Do NOT answer the question yet.\n"
    "You can call an external tool that will generate ONE helper image.\n"
    "The tool can see ALL the original images as context, so your instruction may reference any of them.\n"
    "The helper image may be an annotated version, a zoomed view, a simplified diagram/table, a redraw, "
    "or anything else that you think may help answer the question.\n"
    "Write a SHORT instruction for generating the helper image.\n"
    "Return ONLY the instruction text.\n\n"
)

HELPER_POLICY = (
    "You will see (A) the ORIGINAL input image(s) and (B) an OPTIONAL GENERATED helper image.\n"
    "Answer using evidence from all provided image(s).\n"
)

# ---------------------------------------------------------------------------
# Optional GLM-specific model class (resolved at import time)
# ---------------------------------------------------------------------------
_GLM_CLASS = None
_GLM_CLASS_NAME: Optional[str] = None
for _name in (
    "Glm46VForConditionalGeneration",
    "Glm4vForConditionalGeneration",
    "GLM4VForConditionalGeneration",
    "GlmVForConditionalGeneration",
):
    try:
        _mod = __import__("transformers", fromlist=[_name])
        _cls = getattr(_mod, _name, None)
        if _cls is not None:
            _GLM_CLASS = _cls
            _GLM_CLASS_NAME = _name
            break
    except Exception:
        pass


# ===========================================================================
# Reproducibility
# ===========================================================================

def set_global_seed(seed: int) -> None:
    """
    Set every relevant RNG source for fully reproducible inference.
    Call AFTER setting CUBLAS_WORKSPACE_CONFIG but BEFORE loading models.

    Covers: Python random, PYTHONHASHSEED, NumPy, torch CPU+GPU, cuDNN,
            torch.use_deterministic_algorithms (warn_only so it never crashes).
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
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


# ===========================================================================
# Prompt builders
# ===========================================================================

def _q(s: Dict[str, Any]) -> str:
    return s.get("question", "") or ""

def _meta(s: Dict[str, Any]) -> Dict[str, Any]:
    return s.get("meta", {}) or {}

def stable_hash(obj: Any) -> str:
    """Deterministic SHA-256 hash — invariant to run order, batch size, world size."""
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()

def _shuffled_options(options: List[Any], uid: str, task: str) -> List[Any]:
    """
    Deterministic per-(uid, task) shuffle — every model sees the same option order
    for the same sample regardless of batch size, world size, or resume state.
    Plain random.sample() would change order across runs; this does not.
    """
    rng = random.Random(stable_hash({"uid": uid, "task": task}))
    shuffled = options[:]
    rng.shuffle(shuffled)
    return shuffled

def stable_int_seed(key: str) -> int:
    """Deterministic int in [0, SEED_MOD) derived from key."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % SEED_MOD

def make_gen_seed(seed_base: int, uid: str, sidx: int) -> int:
    return (seed_base + stable_int_seed(f"{uid}::s{sidx}")) % SEED_MOD


def prompt_chartqapro(s: Dict[str, Any]) -> str:
    return build_chartqapro_prompt_template(
        qtype=_meta(s).get("question_type", "") or "", question=_q(s))

def prompt_embspatial(s: Dict[str, Any]) -> str:
    return build_embspatial_prompt_template(
        question=_q(s), options=_meta(s).get("answer_options", []))

def prompt_emma(s: Dict[str, Any]) -> str:
    return build_emma_prompt_template(
        question=_q(s), options=_meta(s).get("options", []))

def prompt_erqa(s: Dict[str, Any]) -> str:      return _q(s)
def prompt_mathvista(s: Dict[str, Any]) -> str: return _q(s)
def prompt_vstar(s: Dict[str, Any]) -> str:     return _q(s)

def prompt_realunify(s: Dict[str, Any]) -> str:
    return build_realunify_prompt_template(
        question=_q(s), option=_meta(s).get("option", []))

def prompt_robospatial(s: Dict[str, Any]) -> str:
    return build_robospatial_prompt_template(question=_q(s))

def prompt_rover(s: Dict[str, Any]) -> str:
    return build_rover_prompt_template(question=_q(s))

def prompt_sat(s: Dict[str, Any]) -> str:
    opts = _meta(s).get("options", []) or []
    uid  = str(s.get("uid", ""))
    return build_sat_prompt_template(
        question=_q(s),
        options=_shuffled_options(opts, uid, "sat_shuffle"))

def prompt_visualogic(s: Dict[str, Any]) -> str:
    return build_visualogic_prompt_template(question=_q(s))

def prompt_visualpuzzles(s: Dict[str, Any]) -> str:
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


# ===========================================================================
# General utilities
# ===========================================================================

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

def safe_uid(uid: str) -> str:
    uid = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(uid))
    return uid[:200]

def load_done_pairs(out_path: str) -> set:
    """Resume key is (uid, sample_idx). Only counts truly successful records."""
    done: set = set()
    if not os.path.exists(out_path):
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                obj  = json.loads(line)
                uid  = obj.get("uid")
                sidx = obj.get("sample_idx", 0)
                if uid is None:
                    continue
                error     = obj.get("error")
                gen_hint  = obj.get("gen_hint") or ""
                out_image = obj.get("output_image")
                pred      = obj.get("pred") or ""
                # Only count as done if no error AND pred is non-empty
                if not error and pred:
                    done.add((str(uid), int(sidx)))
            except Exception:
                pass
    return done


# Retry modes for failed/incomplete records
_RETRY_FULL      = "full"        # error with no hint → redo everything
_RETRY_GEN_ONLY  = "gen_only"   # has hint but no output_image → redo gen + final
_RETRY_FINAL_ONLY= "final_only" # has hint + image but empty pred → redo final only

@dataclass
class _RetryInfo:
    mode:      str
    gen_hint:  str            # existing hint (for gen_only / final_only)
    out_image: Optional[str]  # existing output_image path (for final_only)


def load_retry_pairs(out_path: str) -> Dict[Tuple[str, int], _RetryInfo]:
    """
    Scan outputs.all.jsonl and return records that need retrying.

    Returns dict keyed by (uid, sample_idx) → _RetryInfo describing what to redo:
      - error is not null AND gen_hint == ""       → _RETRY_FULL
      - error is not null AND gen_hint != ""
           AND output_image is null/missing         → _RETRY_GEN_ONLY
      - (error or empty pred) AND gen_hint != ""
           AND output_image exists                  → _RETRY_FINAL_ONLY
    """
    retry: Dict[Tuple[str, int], _RetryInfo] = {}
    if not os.path.exists(out_path):
        return retry
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                obj       = json.loads(line)
                uid       = obj.get("uid")
                sidx      = int(obj.get("sample_idx", 0))
                if uid is None:
                    continue
                key       = (str(uid), sidx)
                error     = obj.get("error")
                gen_hint  = obj.get("gen_hint") or ""
                out_image = obj.get("output_image")  # path or None
                pred      = obj.get("pred") or ""

                # Already fully successful — skip
                if not error and pred:
                    continue

                # Decide retry mode
                if gen_hint == "":
                    # No hint at all → redo everything from Turn 1
                    retry[key] = _RetryInfo(_RETRY_FULL, "", None)
                elif out_image is None or not os.path.exists(str(out_image)):
                    # Has hint but image missing → redo gen + final
                    retry[key] = _RetryInfo(_RETRY_GEN_ONLY, gen_hint, None)
                else:
                    # Has hint + image but pred empty → redo only final inference
                    retry[key] = _RetryInfo(_RETRY_FINAL_ONLY, gen_hint, out_image)
            except Exception:
                pass
    return retry

def load_source_images(
    s: Dict[str, Any], max_images: int
) -> Tuple[List[str], List[Image.Image]]:
    paths = (s.get("source_images", []) or [])[: max(1, max_images)]
    out_paths, out_imgs = [], []
    for p in paths:
        if not p or not os.path.exists(str(p)):
            continue
        try:
            out_imgs.append(to_pil(str(p)))
            out_paths.append(str(p))
        except Exception:
            pass
    return out_paths, out_imgs


# ===========================================================================
# VLM helpers
# ===========================================================================

def _get_tokenizer(processor):
    for attr in ("tokenizer", "tokenizer_fast"):
        tok = getattr(processor, attr, None)
        if tok is not None:
            return tok
    return processor

def _build_chat_prompt(processor, images: List[Image.Image], text: str) -> str:
    """Both Qwen and GLM share the same apply_chat_template interface."""
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": im} for im in images]
                       + [{"type": "text", "text": text}],
        }
    ]
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

def _processor_call(
    processor,
    texts: List[str],
    images_batch: List[List[Image.Image]],
    padding: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Tolerant processor call.
    Tries standard kwargs first; falls back to GLM vision_infos signature.
    Only swallows signature-mismatch TypeErrors — internal errors are re-raised.
    """
    kw = dict(text=texts, images=images_batch, return_tensors="pt", padding=padding)
    try:
        return processor(**kw)
    except TypeError as exc:
        if "unexpected keyword" not in str(exc) and "got multiple" not in str(exc):
            raise  # internal error — surface it

    # GLM vision_infos fallback
    sig = inspect.signature(processor.__call__)
    if "vision_infos" in sig.parameters:
        ip = getattr(processor, "image_processor", None)
        vision_infos = []
        for img_list in images_batch:
            vi = None
            if ip is not None:
                try:
                    out = ip(img_list, return_tensors="pt")
                    vi  = out.get("vision_infos") if isinstance(out, dict) else None
                except Exception:
                    pass
            vision_infos.append(vi)
        return processor(**kw, vision_infos=vision_infos)

    raise RuntimeError("_processor_call: no compatible processor signature found.")

def _decode_generated(
    processor, output_ids: torch.Tensor, input_ids: torch.Tensor
) -> List[str]:
    """
    Decode only newly generated tokens (post-prompt).
    Slices by padded prompt length — correct under left-padding.
    The attention_mask-based approach is WRONG: mask.sum() gives
    non-pad token count, not padded prompt length.
    """
    prompt_len = input_ids.shape[1]
    gen_ids    = output_ids[:, prompt_len:]
    tok = _get_tokenizer(processor)
    if hasattr(tok, "batch_decode"):
        return tok.batch_decode(gen_ids, skip_special_tokens=True,
                                clean_up_tokenization_spaces=False)
    return [tok.decode(row, skip_special_tokens=True) for row in gen_ids]


# ===========================================================================
# VLM loader
# ===========================================================================

def _load_vlm(args, torch_dtype, device):
    """Load processor + VLM for qwen or glm backend."""
    processor = AutoProcessor.from_pretrained(args.vlm, trust_remote_code=True)
    tok = _get_tokenizer(processor)
    if hasattr(tok, "padding_side"):
        tok.padding_side = "left"

    # flash_attention_2 > sdpa > eager
    attn_impl = "flash_attention_2" if args.flash_attn else "sdpa"
    load_kwargs = dict(
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        attn_implementation=attn_impl,
    )

    if args.vlm_backend == "glm":
        model_cls = _GLM_CLASS if _GLM_CLASS is not None else AutoModelForCausalLM
        label = _GLM_CLASS_NAME or "AutoModelForCausalLM (fallback)"
        print(f"[vlm] GLM class: {label}")
    else:
        model_cls = AutoModelForVision2Seq
        print("[vlm] Using AutoModelForVision2Seq (Qwen)")

    model = model_cls.from_pretrained(args.vlm, **load_kwargs).to(device)
    model.eval()
    return processor, model


# ===========================================================================
# Generator helpers (SD3.5 and FLUX Kontext)
# ===========================================================================

def _gen_sd35(
    pipe: StableDiffusion3Img2ImgPipeline,
    init_images: List[Image.Image],
    hints: List[str],
    negs: List[str],
    gens: List[torch.Generator],
    *,
    steps: int,
    strength: float,
    guidance: float,
    short_prompt: str,
    use_t5: bool,
    max_sequence_length: int,
    width: int  = 0,   # 0 = inherit from init image
    height: int = 0,
) -> List[Image.Image]:
    # Build optional size kwargs — omit if 0 so pipeline uses init image dims
    size_kw: Dict[str, int] = {}
    if width  > 0: size_kw["width"]  = width
    if height > 0: size_kw["height"] = height

    empty = [""] * len(hints)
    if use_t5:
        return pipe(
            prompt=[short_prompt] * len(hints),
            negative_prompt=empty,
            prompt_3=hints,
            negative_prompt_3=negs,
            image=init_images,
            strength=strength,
            guidance_scale=guidance,
            num_inference_steps=steps,
            generator=gens,
            max_sequence_length=max_sequence_length,
            **size_kw,
        ).images
    return pipe(
        prompt=hints,
        negative_prompt=negs,
        image=init_images,
        strength=strength,
        guidance_scale=guidance,
        num_inference_steps=steps,
        generator=gens,
        max_sequence_length=max_sequence_length,
        **size_kw,
    ).images


def _safe_flux_call(pipe, **kwargs) -> Any:
    """
    Call FluxKontextPipeline tolerantly.
    Each retry drops exactly one optional key from the ORIGINAL kwargs.
    """
    try:
        return pipe(**kwargs)
    except TypeError:
        pass
    optional = [
        "num_inference_steps", "generator", "negative_prompt",
        "true_cfg_scale", "prompt_2", "negative_prompt_2",
        "width", "height",
    ]
    for k in optional:
        if k not in kwargs:
            continue
        kw2 = {key: val for key, val in kwargs.items() if key != k}
        try:
            return pipe(**kw2)
        except TypeError:
            continue
    kw_min = {k: kwargs[k] for k in ("image", "prompt", "guidance_scale") if k in kwargs}
    return pipe(**kw_min)


def _gen_flux(
    pipe: FluxKontextPipeline,
    init_images: List[Image.Image],
    hints: List[str],
    negs: List[str],
    gens: List[torch.Generator],
    *,
    steps: int,
    guidance: float,
    true_cfg_scale: float,
    use_t5: bool,
    width: int  = 0,   # 0 = model default
    height: int = 0,
) -> List[Image.Image]:
    size_kw: Dict[str, int] = {}
    if width  > 0: size_kw["width"]  = width
    if height > 0: size_kw["height"] = height

    empty = [""] * len(hints)
    if use_t5:
        return _safe_flux_call(
            pipe,
            image=init_images,
            prompt=empty,
            prompt_2=hints,
            guidance_scale=guidance,
            true_cfg_scale=true_cfg_scale,
            num_inference_steps=steps,
            generator=gens,
            negative_prompt=empty,
            negative_prompt_2=negs,
            **size_kw,
        ).images
    return _safe_flux_call(
        pipe,
        image=init_images,
        prompt_2=hints,
        guidance_scale=guidance,
        true_cfg_scale=true_cfg_scale,
        num_inference_steps=steps,
        generator=gens,
        negative_prompt=negs,
        **size_kw,
    ).images



# ===========================================================================
# API-based generator (Gemini imagen / "nano-banana")
# ===========================================================================
# Unlike SD3.5/FLUX which edit only the first image, the API generator
# receives ALL original images as context, giving the model more information
# to work with.  Calls are made concurrently via a thread pool with a
# token-bucket rate limiter to avoid hitting API quotas.
# ---------------------------------------------------------------------------

class _NanoNoImage(Exception):
    """Soft condition: API returned text only, no image.  Not a hard error."""
    pass


class _TokenBucket:
    """Thread-safe token bucket for rate limiting (requests per second)."""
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


_tl = threading.local()  # thread-local storage for API clients

# Global flag — set once in main() before any threads start.
# All genai clients created in any thread will use this setting.
_GENAI_USE_VERTEX: bool = False


def _get_genai_client(api_key: Optional[str]):
    """
    One google.genai Client per (thread, api_key) pair.

    When _GENAI_USE_VERTEX is True, the client is created with
    vertexai=True so calls are routed through the Vertex AI endpoint
    instead of the AI Studio endpoint.  The api_key is the same
    AIza... key from Vertex AI Studio — no OAuth needed.

    Keying by api_key is critical when Gemini is used for BOTH the VLM turn
    and the image generator with different project keys — without this, the
    first key wins for the entire thread and the second key is silently ignored.
    """
    try:
        from google import genai  # type: ignore
    except ImportError:
        raise ImportError(
            "google-genai is required. Install with: pip install google-genai"
        )
    cache_attr = "genai_clients"
    if not hasattr(_tl, cache_attr):
        setattr(_tl, cache_attr, {})
    cache: Dict[Optional[str], Any] = getattr(_tl, cache_attr)
    # Include vertex flag in cache key so switching endpoints gets a new client
    cache_key = (api_key, _GENAI_USE_VERTEX)
    if cache_key not in cache:
        if _GENAI_USE_VERTEX:
            cache[cache_key] = genai.Client(
                api_key=api_key,
                http_options={"api_version": "v1"},
                vertexai=True,
            ) if api_key else genai.Client(
                http_options={"api_version": "v1"},
                vertexai=True,
            )
        else:
            cache[cache_key] = genai.Client(api_key=api_key) if api_key else genai.Client()
    return cache[cache_key]


def _extract_pil_from_genai_response(response) -> Optional[Image.Image]:
    """
    Extract the first inline image from a google.genai response.
    Tries multiple access patterns because the SDK layout varies across versions.
    """
    def _iter_parts(resp):
        if getattr(resp, "parts", None):
            yield from resp.parts
        for cand in (getattr(resp, "candidates", None) or []):
            content = getattr(cand, "content", None)
            for p in (getattr(content, "parts", None) or []):
                yield p

    for part in _iter_parts(response):
        # Standard path: part.inline_data.data (bytes)
        inline = getattr(part, "inline_data", None)
        if inline is not None:
            data = getattr(inline, "data", None)
            if isinstance(data, (bytes, bytearray)):
                return Image.open(io.BytesIO(bytes(data))).convert("RGB")
            # Some SDK versions expose it as a dict
            try:
                data = inline.get("data", None)
                if isinstance(data, (bytes, bytearray)):
                    return Image.open(io.BytesIO(bytes(data))).convert("RGB")
            except Exception:
                pass

        # Fallback: part.as_image()
        try:
            obj = part.as_image()
            if isinstance(obj, Image.Image):
                return obj.convert("RGB")
            data = getattr(obj, "data", None)
            if isinstance(data, (bytes, bytearray)):
                return Image.open(io.BytesIO(bytes(data))).convert("RGB")
        except Exception:
            pass

    return None


def _call_api_generator_one(
    model_name: str,
    hint: str,
    images: List[Image.Image],  # ALL source images (not just first)
    api_key: Optional[str],
) -> Image.Image:
    """
    Single API call to the image-generation model.
    contents = [hint_text, img1, img2, ...]
    Raises _NanoNoImage if the response contains no image (soft skip).

    Resolution: not specified — API decides based on content/context.
    This mirrors how SD/FLUX inherit the init image size implicitly.
    """
    from google.genai import types as _gt  # type: ignore
    client = _get_genai_client(api_key)
    contents = [hint] + images
    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=_gt.GenerateContentConfig(
            response_modalities=["IMAGE", "TEXT"],
        ),
    )

    pil = _extract_pil_from_genai_response(response)
    if pil is not None:
        return pil

    text_bits: List[str] = []
    for part in (getattr(response, "parts", None) or []):
        if getattr(part, "text", None):
            text_bits.append(part.text[:80])
    raise _NanoNoImage(f"no image in response; text={text_bits[:2]}")


def _gen_api_batch(
    jobs: List[Dict[str, Any]],   # each: {uid, sample_idx, hint, images_pil}
    out_img_dir: str,
    model_name: str,
    api_key: Optional[str],
    concurrency: int,
    qps: float,
    retries: int,
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """
    Run all jobs concurrently.  Returns a dict keyed by (uid, sample_idx):
        {"path": str|None, "pil": PIL|None, "error": str|None}
    "error" == None means success; "error" == "api_no_image" is a soft skip
    (final turn will run without helper).
    """
    limiter = _TokenBucket(rate_per_sec=qps, burst=max(1, concurrency))
    results: Dict[Tuple[str, int], Dict[str, Any]] = {}

    def _one(job: Dict[str, Any]) -> Tuple[Tuple[str, int], Dict[str, Any]]:
        uid  = job["uid"]
        sidx = int(job["sample_idx"])
        key  = (uid, sidx)
        limiter.acquire()

        last_err: Optional[str] = None
        for attempt in range(max(1, retries)):
            try:
                pil = _call_api_generator_one(
                    model_name=model_name,
                    hint=job["hint"],
                    images=job["images_pil"],
                    api_key=api_key,
                )
                out_path = os.path.join(out_img_dir, f"{uid}__s{sidx:02d}.png")
                pil.save(out_path)
                return key, {"path": out_path, "pil": pil, "error": None}

            except _NanoNoImage:
                # Soft skip — not retried, not logged as error
                return key, {"path": None, "pil": None, "error": "api_no_image"}

            except Exception as exc:
                last_err = repr(exc)
                wait = min(60.0, (2 ** attempt) + random.random() * 0.25)
                time.sleep(wait)

        return key, {"path": None, "pil": None,
                     "error": f"api_gen_failed: {last_err}"}

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for fut in as_completed([pool.submit(_one, j) for j in jobs]):
            k, v = fut.result()
            results[k] = v

    return results


# ===========================================================================
# OpenAI image generation (gpt-image-1-mini / gpt-image-1 / gpt-image-1.5)
# ===========================================================================
# Uses client.images.edit() — sends ALL source images + hint prompt,
# returns a base64-encoded PNG.  Mirrors the nano-banana interface exactly
# so the rest of flush_batch needs no changes.
# ---------------------------------------------------------------------------

def _call_openai_image_one(
    model_name: str,
    hint: str,
    images: List[Image.Image],
    api_key: Optional[str],
    quality: str = "low",    # "low" | "medium" | "high"
) -> Image.Image:
    """
    Single OpenAI image edit call.
    Sends ALL source images as reference (up to 16 supported).
    Returns PIL Image. Raises on hard error.

    Resolution: not specified (size omitted) — API decides based on input.
    Mirrors how SD/FLUX inherit init image size and nano-banana leaves it
    to the model.
    """
    import base64 as _b64
    from openai import OpenAI  # type: ignore

    client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])

    # Convert PIL images to PNG bytes file-like objects
    image_files = []
    for i, img in enumerate(images):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        image_files.append((f"image_{i}.png", buf, "image/png"))

    result = client.images.edit(
        model=model_name,
        image=[(name, data, mime) for name, data, mime in image_files],
        prompt=hint,
        n=1,
        quality=quality,
        # size intentionally omitted — let the API decide
    )

    b64 = result.data[0].b64_json
    img_bytes = _b64.b64decode(b64)
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


def _gen_openai_image_batch(
    jobs: List[Dict[str, Any]],  # each: {uid, sample_idx, hint, images_pil}
    out_img_dir: str,
    model_name: str,
    api_key: Optional[str],
    concurrency: int,
    rpm: float,
    retries: int,
    quality: str = "low",
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """
    Concurrent OpenAI image generation batch.
    Same return format as _gen_api_batch:
        {(uid, sidx): {"path": str|None, "pil": PIL|None, "error": str|None}}
    """
    limiter = _TokenBucket(rate_per_sec=rpm / 60.0, burst=max(1, concurrency))
    results: Dict[Tuple[str, int], Dict[str, Any]] = {}

    def _one(job: Dict[str, Any]) -> Tuple[Tuple[str, int], Dict[str, Any]]:
        uid  = job["uid"]
        sidx = int(job["sample_idx"])
        key  = (uid, sidx)
        limiter.acquire()

        last_err: Optional[str] = None
        for attempt in range(max(1, retries)):
            try:
                pil = _call_openai_image_one(
                    model_name=model_name,
                    hint=job["hint"],
                    images=job["images_pil"],
                    api_key=api_key,
                    quality=quality,
                )
                out_path = os.path.join(out_img_dir, f"{uid}__s{sidx:02d}.png")
                pil.save(out_path)
                return key, {"path": out_path, "pil": pil, "error": None}

            except Exception as exc:
                last_err = repr(exc)
                msg = str(exc).lower()
                retryable = any(
                    x in msg for x in
                    ("429", "rate", "quota", "503", "502", "overloaded", "timeout")
                )
                if not retryable or attempt == retries - 1:
                    break
                time.sleep(min(8.0, (2 ** attempt) + random.random() * 0.25))

        return key, {"path": None, "pil": None,
                     "error": f"openai_image_failed: {last_err}"}

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for fut in as_completed([pool.submit(_one, j) for j in jobs]):
            k, v = fut.result()
            results[k] = v

    return results
# Uses the same _TokenBucket and ThreadPoolExecutor pattern as the API
# generator so both can run within the same rank without special coordination.
# ---------------------------------------------------------------------------

def _img_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    import base64 as _b64
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return _b64.b64encode(buf.getvalue()).decode()


def _call_vlm_api_one(
    provider:    str,
    model:       str,
    api_key:     Optional[str],
    images:      List[Image.Image],
    text:        str,
    max_tokens:  int,
    temperature: float,
) -> str:
    """Single synchronous VLM API call. Returns response text. Raises on error."""
    if provider == "openai":
        from openai import OpenAI  # type: ignore
        client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])
        content: List[Dict] = []
        for img in images:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{_img_to_b64(img)}"},
            })
        content.append({"type": "text", "text": text})
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.choices[0].message.content or ""

    elif provider == "gemini":
        from google.genai import types as _gt  # type: ignore
        # Use the shared per-(thread, key) client cache so VLM and generator
        # can hold different keys without clobbering each other.
        client = _get_genai_client(api_key or os.environ.get("GEMINI_API_KEY", "") or None)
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
            # Explicit timeout prevents indefinite hangs on slow responses.
            # 120s is generous for a 2048-token response; adjust if needed.
        )
        return resp.text or ""

    elif provider == "anthropic":
        from anthropic import Anthropic  # type: ignore
        client = Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])
        c_ant: List[Dict] = []
        for img in images:
            c_ant.append({
                "type": "image",
                "source": {
                    "type":       "base64",
                    "media_type": "image/png",
                    "data":       _img_to_b64(img),
                },
            })
        c_ant.append({"type": "text", "text": text})
        resp = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": c_ant}],
        )
        return resp.content[0].text or ""

    else:
        raise ValueError(f"Unknown VLM API provider: {provider!r}")


def _vlm_api_batch(
    jobs:        List[Dict[str, Any]],  # each: {idx, images, text}
    provider:    str,
    model:       str,
    api_key:     Optional[str],
    max_tokens:  int,
    temperature: float,
    concurrency: int,
    rpm:         float,
    retries:     int,
) -> Dict[int, Dict[str, Any]]:
    """
    Run VLM API calls concurrently.
    Returns dict keyed by job["idx"]: {"text": str, "error": str|None}
    """
    # rpm → tokens per second for the bucket
    limiter = _TokenBucket(rate_per_sec=rpm / 60.0, burst=max(1, concurrency))
    results: Dict[int, Dict[str, Any]] = {}

    def _one(job: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        idx = job["idx"]
        limiter.acquire()
        logger.debug(f"[vlm_api] idx={idx} calling {provider}/{model} ...")
        last_err: Optional[str] = None
        for attempt in range(max(1, retries)):
            try:
                text = _call_vlm_api_one(
                    provider=provider, model=model, api_key=api_key,
                    images=job["images"], text=job["text"],
                    max_tokens=max_tokens, temperature=temperature,
                )
                logger.debug(f"[vlm_api] idx={idx} ok ({len(text)} chars)")
                logger.warning(f"[vlm_api] idx={idx} done in attempt {attempt+1}/{retries}")
                return idx, {"text": text, "error": None}
            except Exception as exc:
                last_err = repr(exc)
                logger.debug(f"[vlm_api] idx={idx} attempt={attempt} error={last_err[:120]}")
                msg = str(exc).lower()
                retryable = any(
                    x in msg for x in
                    ("429", "rate", "quota", "503", "502", "overloaded", "timeout")
                )
                if not retryable or attempt == retries - 1:
                    break
                wait = min(10.0, (2 ** attempt) + random.random() * 0.25)
                logger.warning(f"[vlm_api] idx={idx} retrying in {wait:.1f}s (attempt {attempt+1}/{retries})")
                time.sleep(wait)
        return idx, {"text": "", "error": f"vlm_api_failed: {last_err}"}

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for fut in as_completed([pool.submit(_one, j) for j in jobs]):
            k, v = fut.result()
            results[k] = v

    return results


@dataclass
class OutRecord:
    uid:              str
    sample_idx:       int
    benchmark:        str
    split:            str
    need_image:       bool           # did planner request a helper image?
    gen_hint:         str            # planner's edit instruction
    gen_seed:         Optional[int]  # diffusion seed (for reproducibility log)
    eval_prompt:      str
    pred:             str
    answer:           Optional[str]
    source_images:    List[str]      # all originals passed to VLM
    gen_init_image:   Optional[str]  # first source image (init for generator)
    output_image:     Optional[str]  # saved helper image path
    meta:             Dict[str, Any]
    error:            Optional[str]
    raw_planner_text: Optional[str]
    raw_model_text:   Optional[str]


# ===========================================================================
# Planner output parsing
# ===========================================================================

_NULL_HINTS = {"none", "no", "n/a", "empty", "null"}

def parse_hint(text: str) -> str:
    """
    Parse planner output into a clean hint string.
    Handles three formats the VLM may produce:

      1. JSON / fenced JSON:  {"need_image": true/false, "hint": "..."}
         need_image=false  → empty (skip generation)
         hint field        → used as hint

      2. YES/NO prefix:  "YES: annotate the bounding boxes"
                         "NO"  → empty

      3. Plain text:     returned as-is (trimmed, length-capped)
    """
    t = (text or "").strip()
    if not t or t.lower() in _NULL_HINTS:
        return ""

    # Format 1: JSON or fenced JSON
    if (t.startswith("{") and t.endswith("}")) or (t.startswith("```") and "{" in t):
        tt = re.sub(r"^```(json)?", "", t, flags=re.IGNORECASE).strip()
        tt = re.sub(r"```$", "", tt).strip()
        try:
            obj = json.loads(tt)
            if obj.get("need_image", True) is False:
                return ""
            hint = (obj.get("hint", "") or "").strip()
            return hint[:400]
        except Exception:
            pass  # fall through to plain-text handling

    # Format 2: YES/NO prefix
    m = re.match(r"^(YES|NO)\s*[:\-]?\s*(.*)$", t, flags=re.IGNORECASE | re.DOTALL)
    if m:
        if m.group(1).upper() == "NO":
            return ""
        return (m.group(2) or "").strip()[:400]

    # Format 3: plain text
    return re.sub(r"\s+", " ", t).strip()[:400]


def _write_rec(f, rec: OutRecord) -> None:
    f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Unified interleaved 2-turn VLM + Img2Img inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # VLM
    ap.add_argument("--vlm", default="",
                    help="HF model path/id for local VLM. Not needed when --vlm_backend api.")
    ap.add_argument("--vlm_backend", choices=["qwen", "glm", "api"], default="qwen",
                    help=(
                        "'qwen' → AutoModelForVision2Seq (local GPU).\n"
                        "'glm'  → Glm46VForConditionalGeneration (local GPU).\n"
                        "'api'  → remote API (OpenAI / Gemini / Anthropic); "
                        "no GPU needed for VLM, no --vlm required."
                    ))
    ap.add_argument("--flash_attn", action="store_true",
                    help="Use flash_attention_2 on local VLM. Falls back to sdpa otherwise.")
    ap.add_argument("--batch_size",       type=int,   default=2)
    ap.add_argument("--max_tokens_plan",  type=int,   default=2048,
                    help="Max new tokens for the planner turn. "
                         "Thinking models need more headroom (2048+).")
    ap.add_argument("--max_tokens_final", type=int,   default=8192,
                    help="Max new tokens for the final answer turn. "
                         "Set high enough to avoid truncated reasoning chains.")
    ap.add_argument("--temperature",      type=float, default=0.0,
                    help="Sampling temperature for VLM (local and API). 0 = greedy.")

    # VLM API knobs (used when --vlm_backend api)
    vlm_api = ap.add_argument_group("VLM API backend (--vlm_backend api)")
    vlm_api.add_argument("--vlm_provider",
                         choices=["openai", "gemini", "anthropic"], default="openai",
                         help="API provider for the VLM")
    vlm_api.add_argument("--vlm_model",   type=str, default="gpt-4o",
                         help="Model name for the VLM API call")
    vlm_api.add_argument("--vlm_api_key", type=str, default="",
                         help="API key; if empty uses the provider's env var "
                              "(OPENAI_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY)")
    vlm_api.add_argument("--vlm_api_concurrency", type=int, default=8,
                         help="Concurrent VLM API calls per rank")
    vlm_api.add_argument("--vlm_api_rpm", type=float, default=60,
                         help="VLM API requests per minute (token bucket)")
    vlm_api.add_argument("--vlm_api_retries", type=int, default=4,
                         help="Retry attempts on transient VLM API errors")

    # Data
    ap.add_argument("--input_jsonl", required=True)
    ap.add_argument("--out_dir",     required=True)
    ap.add_argument("--max_images",  type=int, default=10)

    # Generator
    ap.add_argument("--gen_backend", choices=["sd3.5", "flux", "api", "openai_image"],
                    default="sd3.5",
                    help=(
                        "'sd3.5' / 'flux'   — local diffusion model (needs --gen_model).\n"
                        "'api'              — Gemini image generation API (nano-banana).\n"
                        "'openai_image'     — OpenAI gpt-image-1-mini / gpt-image-1 / gpt-image-1.5."
                    ))
    ap.add_argument("--gen_model", default="",
                    help="HF path/id for SD3.5/FLUX, or model name for openai_image "
                         "(e.g. gpt-image-1-mini). Not used when --gen_backend api.")
    ap.add_argument("--dtype",       choices=["bf16", "fp16"], default="bf16")

    # SD3.5 knobs
    ap.add_argument("--sd35_steps",               type=int,   default=28)
    ap.add_argument("--sd35_strength",            type=float, default=0.6)
    ap.add_argument("--sd35_guidance",            type=float, default=5.0)
    ap.add_argument("--sd35_use_t5",              action="store_true")
    ap.add_argument("--sd35_short_prompt",        type=str,
                    default="edit only, preserve composition")
    ap.add_argument("--sd35_max_sequence_length", type=int,   default=512)
    ap.add_argument("--sd35_width",               type=int,   default=0,
                    help="Output width for SD3.5 (0 = match init image size).")
    ap.add_argument("--sd35_height",              type=int,   default=0,
                    help="Output height for SD3.5 (0 = match init image size).")

    # FLUX knobs
    ap.add_argument("--flux_steps",          type=int,   default=28)
    ap.add_argument("--flux_guidance",       type=float, default=2.5)
    ap.add_argument("--flux_true_cfg_scale", type=float, default=1.0)
    ap.add_argument("--flux_use_t5",         action="store_true")

    # API generator knobs (used when --gen_backend api)
    ap.add_argument("--api_gen_model",       type=str, default="gemini-2.0-flash-preview-image-generation",
                    help="Gemini model name for image generation")
    ap.add_argument("--api_gen_key",         type=str, default="",
                    help="Gemini API key for image generation. "
                         "If empty, uses GEN_GEMINI_API_KEY env var, "
                         "then falls back to GOOGLE_API_KEY. "
                         "Can differ from --vlm_api_key when VLM is also Gemini.")
    ap.add_argument("--api_gen_concurrency", type=int, default=4,
                    help="Per-rank concurrent API calls")
    ap.add_argument("--api_gen_rpm",         type=float, default=60.0,
                    help="Per-rank requests per minute for image generation "
                         "(Nano Banana limit: 500 RPM). Same unit as --vlm_api_rpm.")
    ap.add_argument("--api_gen_retries",     type=int, default=3,
                    help="Retry attempts on transient API errors")

    # Vertex AI routing
    ap.add_argument("--gemini_use_vertex", action="store_true",
                    help="Route all Gemini API calls (VLM + generator) through the "
                         "Vertex AI endpoint instead of AI Studio. "
                         "Use the AIza... key from "
                         "console.cloud.google.com/vertex-ai/studio/settings/api-key. "
                         "Quota and billing will be charged to the linked GCP project.")

    # OpenAI image generation knobs (used when --gen_backend openai_image)
    ap.add_argument("--openai_image_key",         type=str, default="",
                    help="OpenAI API key for image generation. "
                         "If empty, uses OPENAI_API_KEY env var.")
    ap.add_argument("--openai_image_quality",     type=str, default="low",
                    choices=["low", "medium", "high"],
                    help="Image quality. low=$0.005, medium=$0.011, high=$0.036 per image "
                         "(gpt-image-1-mini). low is recommended for VQA helper images.")
    ap.add_argument("--openai_image_concurrency", type=int, default=4,
                    help="Concurrent image generation requests.")
    ap.add_argument("--openai_image_rpm",         type=float, default=60.0,
                    help="Requests per minute limit for OpenAI image generation.")
    ap.add_argument("--openai_image_retries",     type=int, default=3,
                    help="Retry attempts on transient errors.")

    # Reproducibility & control
    ap.add_argument("--seed", type=int, default=42,
                    help="Base global seed. Each rank uses seed+rank. "
                         "Per-sample shuffles and diffusion seeds are content-derived "
                         "via stable_hash — independent of this value.")
    ap.add_argument("--seed_base", type=int, default=1234,
                    help="Base for per-sample diffusion seeds: "
                         "(seed_base + stable_int_seed(uid::sidx)) %% SEED_MOD")
    ap.add_argument("--num_samples",   type=int,  default=1)
    ap.add_argument("--resume",        action="store_true")
    ap.add_argument("--retry_errors",  action="store_true",
                    help="When resuming, also retry failed/incomplete records from "
                         "outputs.all.jsonl:\n"
                         "  - error + no gen_hint       → full re-run from Turn 1\n"
                         "  - error + gen_hint, no image → redo gen + Turn 2\n"
                         "  - error/empty pred + image   → redo Turn 2 only\n"
                         "Overwrites the old record in the output file.")
    ap.add_argument("--delete_shards", action="store_true")
    ap.add_argument("--limit", type=int, default=0,
                    help="If >0, truncate dataset to this many samples before sharding. "
                         "Use for quick smoke-tests, e.g. --limit 5.")

    args = ap.parse_args()

    # Validate
    if args.gen_backend in ("sd3.5", "flux") and not args.gen_model:
        ap.error(f"--gen_model is required when --gen_backend {args.gen_backend}")
    if args.gen_backend == "openai_image" and not args.gen_model:
        args.gen_model = "gpt-image-1-mini"   # sensible default
    if args.vlm_backend in ("qwen", "glm") and not args.vlm:
        ap.error("--vlm is required when --vlm_backend is qwen or glm")

    # Planner prompt: local generators can only edit img0; API generators see all images
    planner_instruction = (
        PLANNER_INSTRUCTION_API
        if args.gen_backend == "api"
        else PLANNER_INSTRUCTION_LOCAL
    )

    # Set Vertex routing flag BEFORE any threads or API clients are created.
    global _GENAI_USE_VERTEX
    _GENAI_USE_VERTEX = args.gemini_use_vertex
    if _GENAI_USE_VERTEX:
        print("[genai] Using Vertex AI endpoint (vertexai=True)")

    # CUBLAS must be set BEFORE CUDA / Accelerator initialises
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    accelerator = Accelerator()
    rank   = accelerator.process_index
    world  = accelerator.num_processes
    device = accelerator.device

    set_global_seed(args.seed + rank)

    ensure_dir(args.out_dir)
    img_dir  = os.path.join(args.out_dir, "images")
    ensure_dir(img_dir)

    out_path   = os.path.join(args.out_dir, f"outputs.rank{rank}.jsonl")
    all_path   = os.path.join(args.out_dir, "outputs.all.jsonl")

    # Resume: read done pairs from shard file if present, else fall back to
    # outputs.all.jsonl (which is what remains after --delete_shards).
    # This means --resume works correctly across day boundaries even when
    # shards were deleted after the previous run completed.
    if args.resume:
        if os.path.exists(out_path):
            done_pairs = load_done_pairs(out_path)
        elif os.path.exists(all_path):
            done_pairs = load_done_pairs(all_path)
            print(f"[rank{rank}] resume: reading from outputs.all.jsonl")
        else:
            done_pairs = set()
    else:
        done_pairs = set()

    # Retry map: (uid, sidx) → _RetryInfo for records that need partial/full re-run
    retry_pairs: Dict[Tuple[str, int], _RetryInfo] = {}
    if args.resume and args.retry_errors:
        src = all_path if os.path.exists(all_path) else out_path
        if os.path.exists(src):
            retry_pairs = load_retry_pairs(src)
            if retry_pairs:
                counts = {}
                for ri in retry_pairs.values():
                    counts[ri.mode] = counts.get(ri.mode, 0) + 1
                print(f"[rank{rank}] retry_errors: {len(retry_pairs)} records to retry  {counts}")

    if done_pairs:
        print(f"[rank{rank}] resume: {len(done_pairs)} done (uid,sidx) pairs")

    # Load data
    all_samples = load_jsonl(args.input_jsonl)
    if args.limit > 0:
        all_samples = all_samples[: args.limit]
        print(f"[rank{rank}] --limit {args.limit}: using {len(all_samples)} samples")
    shard       = shard_contiguous(all_samples, world=world, rank=rank)
    print(f"[rank{rank}] total={len(all_samples)} shard={len(shard)} world={world}")

    # ── VLM setup ──────────────────────────────────────────────────────────
    processor = vlm = None  # only used for local backends
    vlm_api_key: Optional[str] = None

    if args.vlm_backend in ("qwen", "glm"):
        torch_dtype = (
            torch.bfloat16 if (torch.cuda.is_available() and args.dtype == "bf16")
            else torch.float16
        )
        processor, vlm = _load_vlm(args, torch_dtype, device)
        print(f"[vlm] local backend={args.vlm_backend}  model={args.vlm}")
    else:
        # API VLM — no model loaded on GPU
        # Key priority: --vlm_api_key > provider-specific env var > generic fallback
        _vlm_env_map = {
            "openai":    "OPENAI_API_KEY",
            "gemini":    "VLM_GEMINI_API_KEY",   # separate from GEN_GEMINI_API_KEY
            "anthropic": "ANTHROPIC_API_KEY",
        }
        vlm_api_key = (
            args.vlm_api_key
            or os.environ.get(_vlm_env_map.get(args.vlm_provider, ""), "")
            or os.environ.get("GOOGLE_API_KEY", "") if args.vlm_provider == "gemini" else ""
            or None
        )
        print(f"[vlm] API backend  provider={args.vlm_provider}  model={args.vlm_model}  "
              f"concurrency={args.vlm_api_concurrency}  rpm={args.vlm_api_rpm}")

    gen_kwargs_plan  = dict(max_new_tokens=args.max_tokens_plan,  do_sample=False, use_cache=True)
    gen_kwargs_final = dict(max_new_tokens=args.max_tokens_final, do_sample=False, use_cache=True)

    # Load local generator (skip for api backend)
    gen_pipe: Any = None
    if args.gen_backend == "sd3.5":
        gen_pipe = StableDiffusion3Img2ImgPipeline.from_pretrained(
            args.gen_model, torch_dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float16
        ).to(device)
        gen_pipe.set_progress_bar_config(disable=True)
        print(f"[gen] SD3.5 loaded: {args.gen_model}")
    elif args.gen_backend == "flux":
        gen_pipe = FluxKontextPipeline.from_pretrained(
            args.gen_model, torch_dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float16
        ).to(device)
        print(f"[gen] FLUX loaded: {args.gen_model}")
    elif args.gen_backend == "openai_image":
        openai_image_key = (
            args.openai_image_key
            or os.environ.get("OPENAI_IMAGE_KEY", "")
            or os.environ.get("OPENAI_API_KEY", "")
            or None
        )
        print(f"[gen] OpenAI image: {args.gen_model}  quality={args.openai_image_quality}  "
              f"concurrency={args.openai_image_concurrency}  rpm={args.openai_image_rpm}")
    else:
        # Dedicated env var for generator key so it can differ from VLM key.
        # Priority: --api_gen_key flag > GEN_GEMINI_API_KEY > GOOGLE_API_KEY
        api_key = (
            args.api_gen_key
            or os.environ.get("GEN_GEMINI_API_KEY", "")
            or os.environ.get("GOOGLE_API_KEY", "")
            or None
        )
        print(f"[gen] Gemini API backend: {args.api_gen_model}  "
              f"concurrency={args.api_gen_concurrency}  rpm={args.api_gen_rpm}")

    n_written = n_skipped = 0
    buf: List[Dict[str, Any]] = []

    pbar = tqdm(
        total=len(shard),
        desc=f"[rank{rank}] interleave",
        disable=not accelerator.is_local_main_process,
        dynamic_ncols=True,
    )

    # Helper to overwrite a record in the output file by uid+sidx
    def _overwrite_rec(out_file_path: str, uid: str, sidx: int, new_rec: OutRecord) -> None:
        """Replace the line matching (uid, sidx) in out_file_path with new_rec."""
        if not os.path.exists(out_file_path):
            return
        new_line = json.dumps(asdict(new_rec), ensure_ascii=False)
        lines = []
        with open(out_file_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    lines.append(line)
                    continue
                try:
                    obj = json.loads(stripped)
                    if obj.get("uid") == uid and int(obj.get("sample_idx", -1)) == sidx:
                        lines.append(new_line + "\n")
                        continue
                except Exception:
                    pass
                lines.append(line)
        with open(out_file_path, "w", encoding="utf-8") as f:
            f.writelines(lines)

    # ------------------------------------------------------------------
    def flush_batch(batch: List[Dict[str, Any]], f) -> None:
        nonlocal n_written, n_skipped

        # Expand batch x num_samples, skip already-done pairs
        # For retry_pairs: include them but tag with retry mode
        expanded: List[Tuple[Dict[str, Any], int, Optional[_RetryInfo]]] = []
        for s in batch:
            uid = safe_uid(s.get("uid", ""))
            for sidx in range(args.num_samples):
                key = (uid, sidx)
                if key in retry_pairs:
                    # Always include retry items regardless of done_pairs
                    expanded.append((s, sidx, retry_pairs[key]))
                elif args.resume and key in done_pairs:
                    n_skipped += 1
                    continue
                else:
                    expanded.append((s, sidx, None))

        if not expanded:
            return

        # --- Pre-load images -------------------------------------------
        plan_prompts:      List[str]                        = []
        plan_images_batch: List[List[Image.Image]]          = []
        plan_items:        List[Tuple[Dict[str, Any], int]] = []
        plan_retry:        List[Optional[_RetryInfo]]       = []  # parallel to plan_items
        src_paths_all:     List[List[str]]                  = []
        imgs_all:          List[List[Image.Image]]          = []
        init_img0:         List[Image.Image]                = []
        init_path0:        List[Optional[str]]              = []
        item_seeds:        List[int]                        = []

        for s, sidx, retry_info in expanded:
            uid   = safe_uid(s.get("uid", ""))
            paths, imgs = load_source_images(s, max_images=args.max_images)

            if not imgs:
                _write_rec(f, OutRecord(
                    uid=uid, sample_idx=sidx,
                    benchmark=str(s.get("benchmark", "")),
                    split=str(s.get("split", "")),
                    need_image=False, gen_hint="", gen_seed=None,
                    eval_prompt=build_eval_prompt(s), pred="",
                    answer=s.get("answer"), source_images=paths,
                    gen_init_image=None, output_image=None,
                    meta=s.get("meta", {}) or {},
                    error="missing_all_source_images",
                    raw_planner_text=None, raw_model_text=None,
                ))
                n_written += 1
                continue

            seed  = make_gen_seed(args.seed_base, uid, sidx)
            qtext = build_eval_prompt(s)
            if args.vlm_backend in ("qwen", "glm"):
                chat = _build_chat_prompt(processor, imgs, planner_instruction + qtext)
            else:
                chat = planner_instruction + qtext

            plan_prompts.append(chat)
            plan_images_batch.append(imgs)
            plan_items.append((s, sidx))
            plan_retry.append(retry_info)
            src_paths_all.append(paths)
            imgs_all.append(imgs)
            init_img0.append(imgs[0])
            init_path0.append(paths[0] if paths else None)
            item_seeds.append(seed)

        if not plan_items:
            return

        hints = [""] * len(plan_items)

        # For retry items with existing hints, skip Turn 1 entirely
        full_run_idx   = [i for i, ri in enumerate(plan_retry)
                          if ri is None or ri.mode == _RETRY_FULL]
        skip_turn1_idx = [i for i, ri in enumerate(plan_retry)
                          if ri is not None and ri.mode in (_RETRY_GEN_ONLY, _RETRY_FINAL_ONLY)]

        # Pre-fill hints from existing retry info (skip Turn 1 for these)
        for i in skip_turn1_idx:
            hints[i] = plan_retry[i].gen_hint

        # --- Turn 1: planner (only for full-run items) ----------------
        plan_decoded: List[str] = [""] * len(plan_items)

        if full_run_idx:
            full_prompts = [plan_prompts[i]      for i in full_run_idx]
            full_images  = [plan_images_batch[i] for i in full_run_idx]

            if args.vlm_backend in ("qwen", "glm"):
                # ── local ──────────────────────────────────────────────
                try:
                    plan_inputs = _processor_call(
                        processor, full_prompts, full_images, padding=True
                    )
                    plan_inputs.pop("token_type_ids", None)
                    plan_inputs = {k: v.to(device) for k, v in plan_inputs.items()}
                    with torch.no_grad():
                        plan_out_ids = vlm.generate(**plan_inputs, **gen_kwargs_plan)
                    decoded = _decode_generated(
                        processor, plan_out_ids, plan_inputs["input_ids"]
                    )
                    for k, i in enumerate(full_run_idx):
                        plan_decoded[i] = decoded[k]
                except Exception as exc:
                    err = f"planner_generate_failed: {repr(exc)}"
                    for i in full_run_idx:
                        (s, sidx), paths, seed = plan_items[i], src_paths_all[i], item_seeds[i]
                        uid = safe_uid(s.get("uid", ""))
                        _write_rec(f, OutRecord(
                            uid=uid, sample_idx=sidx,
                            benchmark=str(s.get("benchmark", "")),
                            split=str(s.get("split", "")),
                            need_image=False, gen_hint="", gen_seed=seed,
                            eval_prompt=build_eval_prompt(s), pred="",
                            answer=s.get("answer"), source_images=paths,
                            gen_init_image=paths[0] if paths else None,
                            output_image=None, meta=s.get("meta", {}) or {},
                            error=err, raw_planner_text=None, raw_model_text=None,
                        ))
                        n_written += 1
                    # Remove failed full_run items from plan_items
                    keep = [i for i in range(len(plan_items)) if i not in set(full_run_idx)]
                    if not keep and not skip_turn1_idx:
                        return
                    plan_items    = [plan_items[i]    for i in keep]
                    plan_retry    = [plan_retry[i]    for i in keep]
                    src_paths_all = [src_paths_all[i] for i in keep]
                    imgs_all      = [imgs_all[i]       for i in keep]
                    init_img0     = [init_img0[i]      for i in keep]
                    init_path0    = [init_path0[i]     for i in keep]
                    item_seeds    = [item_seeds[i]     for i in keep]
                    plan_decoded  = [plan_decoded[i]   for i in keep]
                    hints         = [hints[i]           for i in keep]

            else:
                # ── API VLM ────────────────────────────────────────────
                jobs = [
                    {"idx": k, "images": full_images[k], "text": full_prompts[k]}
                    for k in range(len(full_run_idx))
                ]
                api_res = _vlm_api_batch(
                    jobs=jobs,
                    provider=args.vlm_provider,
                    model=args.vlm_model,
                    api_key=vlm_api_key,
                    max_tokens=args.max_tokens_plan,
                    temperature=args.temperature,
                    concurrency=args.vlm_api_concurrency,
                    rpm=args.vlm_api_rpm,
                    retries=args.vlm_api_retries,
                )
                failed_full = []
                for k, i in enumerate(full_run_idx):
                    r = api_res.get(k, {"text": "", "error": "vlm_api_missing_result"})
                    if r["error"]:
                        (s, sidx), paths, seed = plan_items[i], src_paths_all[i], item_seeds[i]
                        uid = safe_uid(s.get("uid", ""))
                        _write_rec(f, OutRecord(
                            uid=uid, sample_idx=sidx,
                            benchmark=str(s.get("benchmark", "")),
                            split=str(s.get("split", "")),
                            need_image=False, gen_hint="", gen_seed=seed,
                            eval_prompt=build_eval_prompt(s), pred="",
                            answer=s.get("answer"), source_images=paths,
                            gen_init_image=paths[0] if paths else None,
                            output_image=None, meta=s.get("meta", {}) or {},
                            error=r["error"], raw_planner_text=None, raw_model_text=None,
                        ))
                        n_written += 1
                        failed_full.append(i)
                    else:
                        plan_decoded[i] = r["text"]

                if failed_full:
                    keep = [i for i in range(len(plan_items)) if i not in set(failed_full)]
                    if not keep:
                        return
                    plan_items    = [plan_items[i]    for i in keep]
                    plan_retry    = [plan_retry[i]    for i in keep]
                    src_paths_all = [src_paths_all[i] for i in keep]
                    imgs_all      = [imgs_all[i]       for i in keep]
                    init_img0     = [init_img0[i]      for i in keep]
                    init_path0    = [init_path0[i]     for i in keep]
                    item_seeds    = [item_seeds[i]     for i in keep]
                    plan_decoded  = [plan_decoded[i]   for i in keep]
                    hints         = [hints[i]           for i in keep]

        # Parse hints for full-run items; keep pre-filled hints for skip_turn1 items
        for i, decoded in enumerate(plan_decoded):
            if decoded:  # only override if Turn 1 actually ran
                hints[i] = parse_hint(decoded)

        # --- Tool: generate helper images -----------------------------------
        helper_imgs:  List[Optional[Image.Image]] = [None] * len(plan_items)
        helper_paths: List[Optional[str]]         = [None] * len(plan_items)
        tool_errs:    List[Optional[str]]          = [None] * len(plan_items)

        # For final_only retries: pre-fill helper from existing image, skip gen
        for i, ri in enumerate(plan_retry):
            if ri is not None and ri.mode == _RETRY_FINAL_ONLY and ri.out_image:
                try:
                    helper_imgs[i]  = to_pil(ri.out_image)
                    helper_paths[i] = ri.out_image
                except Exception:
                    pass  # if image load fails, fall through to no-helper final

        # Only run gen for items with a hint AND not already have a helper image
        gen_idx = [i for i, h in enumerate(hints)
                   if h and helper_imgs[i] is None]
        if gen_idx:
            if args.gen_backend == "api":
                # ── Gemini nano-banana path ───────────────────────────────
                jobs = [
                    {
                        "uid":        safe_uid(plan_items[i][0].get("uid", "")),
                        "sample_idx": int(plan_items[i][1]),
                        "hint":       hints[i],
                        "images_pil": imgs_all[i],   # ALL source images
                    }
                    for i in gen_idx
                ]
                api_results = _gen_api_batch(
                    jobs=jobs,
                    out_img_dir=img_dir,
                    model_name=args.api_gen_model,
                    api_key=api_key,
                    concurrency=args.api_gen_concurrency,
                    qps=args.api_gen_rpm / 60.0,
                    retries=args.api_gen_retries,
                )
                for i in gen_idx:
                    uid  = safe_uid(plan_items[i][0].get("uid", ""))
                    sidx = int(plan_items[i][1])
                    r    = api_results.get((uid, sidx))
                    if r is None:
                        tool_errs[i] = "api_gen_missing_result"
                        continue
                    err = r["error"]
                    if err and err != "api_no_image":
                        tool_errs[i] = err
                    helper_paths[i] = r["path"]
                    helper_imgs[i]  = r["pil"]

            elif args.gen_backend == "openai_image":
                # ── OpenAI gpt-image-1-mini / gpt-image-1 path ───────────
                # Passes ALL source images (up to 16 supported by API).
                jobs = [
                    {
                        "uid":        safe_uid(plan_items[i][0].get("uid", "")),
                        "sample_idx": int(plan_items[i][1]),
                        "hint":       hints[i],
                        "images_pil": imgs_all[i],
                    }
                    for i in gen_idx
                ]
                oai_results = _gen_openai_image_batch(
                    jobs=jobs,
                    out_img_dir=img_dir,
                    model_name=args.gen_model,
                    api_key=openai_image_key,
                    concurrency=args.openai_image_concurrency,
                    rpm=args.openai_image_rpm,
                    retries=args.openai_image_retries,
                    quality=args.openai_image_quality,
                )
                for i in gen_idx:
                    uid  = safe_uid(plan_items[i][0].get("uid", ""))
                    sidx = int(plan_items[i][1])
                    r    = oai_results.get((uid, sidx))
                    if r is None:
                        tool_errs[i] = "openai_image_missing_result"
                        continue
                    if r["error"]:
                        tool_errs[i] = r["error"]
                    helper_paths[i] = r["path"]
                    helper_imgs[i]  = r["pil"]

            else:
                # ── Local diffusion path ──────────────────────────────────
                # Uses only init_img0 (first source image) as init.
                try:
                    out_imgs = (
                        _gen_sd35(
                            gen_pipe,
                            init_images=[init_img0[i]  for i in gen_idx],
                            hints      =[hints[i]       for i in gen_idx],
                            negs       =[""] * len(gen_idx),
                            gens       =[torch.Generator(device=str(device))
                                         .manual_seed(item_seeds[i]) for i in gen_idx],
                            steps=args.sd35_steps, strength=args.sd35_strength,
                            guidance=args.sd35_guidance,
                            short_prompt=args.sd35_short_prompt,
                            use_t5=args.sd35_use_t5,
                            max_sequence_length=args.sd35_max_sequence_length,
                        )
                        if args.gen_backend == "sd3.5" else
                        _gen_flux(
                            gen_pipe,
                            init_images=[init_img0[i]  for i in gen_idx],
                            hints      =[hints[i]       for i in gen_idx],
                            negs       =[""] * len(gen_idx),
                            gens       =[torch.Generator(device=str(device))
                                         .manual_seed(item_seeds[i]) for i in gen_idx],
                            steps=args.flux_steps, guidance=args.flux_guidance,
                            true_cfg_scale=args.flux_true_cfg_scale,
                            use_t5=args.flux_use_t5,
                        )
                    )
                    for k, i in enumerate(gen_idx):
                        s, sidx  = plan_items[i]
                        uid      = safe_uid(s.get("uid", ""))
                        img_path = os.path.join(img_dir, f"{uid}__s{sidx:02d}.png")
                        try:
                            out_imgs[k].save(img_path)
                            helper_imgs[i]  = out_imgs[k]
                            helper_paths[i] = img_path
                        except Exception as exc:
                            tool_errs[i] = f"helper_save_failed: {repr(exc)}"

                except Exception as exc:
                    for i in gen_idx:
                        tool_errs[i] = f"gen_failed: {repr(exc)}"

        # --- Turn 2: final answer --------------------------------------
        final_outputs: List[str]           = [""] * len(plan_items)
        final_raw:     List[Optional[str]] = [None] * len(plan_items)
        final_errs:    List[Optional[str]] = [None] * len(plan_items)

        idx_with    = [i for i, h in enumerate(hints)
                       if h and helper_imgs[i] is not None and tool_errs[i] is None]
        idx_without = [i for i in range(len(plan_items)) if i not in set(idx_with)]

        def _run_final(sub_indices: List[int], use_helper: bool) -> None:
            if not sub_indices:
                return

            # Build per-item (images, text) regardless of backend
            item_images: List[List[Image.Image]] = []
            item_texts:  List[str]               = []
            for i in sub_indices:
                s, _ = plan_items[i]
                imgs = imgs_all[i]
                qtext = build_eval_prompt(s)
                if use_helper and helper_imgs[i] is not None:
                    text  = qtext + "\n\n" + HELPER_POLICY + "\nReturn only the final answer."
                    imgs2 = imgs + [helper_imgs[i]]
                else:
                    text  = qtext + "\n\nReturn only the final answer."
                    imgs2 = imgs
                item_images.append(imgs2)
                item_texts.append(text)

            if args.vlm_backend in ("qwen", "glm"):
                # ── local ──────────────────────────────────────────────
                prompts      = [_build_chat_prompt(processor, im, t)
                                for im, t in zip(item_images, item_texts)]
                try:
                    fin_inputs = _processor_call(
                        processor, prompts, item_images, padding=True
                    )
                    fin_inputs.pop("token_type_ids", None)
                    fin_inputs = {k: v.to(device) for k, v in fin_inputs.items()}
                    with torch.no_grad():
                        fin_out_ids = vlm.generate(**fin_inputs, **gen_kwargs_final)
                    fin_decoded = _decode_generated(
                        processor, fin_out_ids, fin_inputs["input_ids"]
                    )
                    for i, raw in zip(sub_indices, fin_decoded):
                        final_raw[i]     = raw
                        final_outputs[i] = (raw or "").strip()
                except Exception as exc:
                    err = f"final_generate_failed: {repr(exc)}"
                    for i in sub_indices:
                        final_errs[i] = err

            else:
                # ── API VLM ────────────────────────────────────────────
                jobs = [
                    {"idx": i, "images": item_images[k], "text": item_texts[k]}
                    for k, i in enumerate(sub_indices)
                ]
                api_res = _vlm_api_batch(
                    jobs=jobs,
                    provider=args.vlm_provider,
                    model=args.vlm_model,
                    api_key=vlm_api_key,
                    max_tokens=args.max_tokens_final,
                    temperature=args.temperature,
                    concurrency=args.vlm_api_concurrency,
                    rpm=args.vlm_api_rpm,
                    retries=args.vlm_api_retries,
                )
                for i in sub_indices:
                    r = api_res.get(i, {"text": "", "error": "vlm_api_missing_result"})
                    if r["error"]:
                        final_errs[i] = r["error"]
                    else:
                        final_raw[i]     = r["text"]
                        final_outputs[i] = (r["text"] or "").strip()

        _run_final(idx_with,    use_helper=True)
        _run_final(idx_without, use_helper=False)

        # --- Write records ---------------------------------------------
        for i, ((s, sidx), raw_plan) in enumerate(zip(plan_items, plan_decoded)):
            uid  = safe_uid(s.get("uid", ""))
            hint = hints[i]
            err: Optional[str] = (
                tool_errs[i] or final_errs[i] or
                ("empty_final_output" if not final_outputs[i] else None)
            )
            rec = OutRecord(
                uid=uid, sample_idx=int(sidx),
                benchmark=str(s.get("benchmark", "")),
                split=str(s.get("split", "")),
                need_image=bool(hint),
                gen_hint=hint,
                gen_seed=item_seeds[i] if hint else None,
                eval_prompt=build_eval_prompt(s),
                pred=final_outputs[i],
                answer=s.get("answer"),
                source_images=src_paths_all[i],
                gen_init_image=init_path0[i],
                output_image=helper_paths[i],
                meta=s.get("meta", {}) or {},
                error=err,
                raw_planner_text=raw_plan,
                raw_model_text=final_raw[i],
            )
            ri = plan_retry[i]
            if ri is not None and args.retry_errors:
                # Overwrite the existing record in outputs.all.jsonl
                src = all_path if os.path.exists(all_path) else out_path
                _overwrite_rec(src, uid, int(sidx), rec)
            else:
                _write_rec(f, rec)
            n_written += 1

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    with open(out_path, "a", encoding="utf-8") as f:
        for s in shard:
            pbar.update(1)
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

    # ------------------------------------------------------------------
    # Merge — poll for shard files instead of barrier
    # accelerator.wait_for_everyone() calls torch.distributed.barrier()
    # which deadlocks when ranks finish at different times (NCCL timeout).
    # File polling is safe because each rank writes to its own file.
    # ------------------------------------------------------------------
    print(f"[rank{rank}] wrote={n_written} skipped={n_skipped} out={out_path}")

    if accelerator.is_main_process:
        expected   = [os.path.join(args.out_dir, f"outputs.rank{r}.jsonl")
                      for r in range(world)]
        wait_secs  = 5
        max_wait   = 300
        waited     = 0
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

        merged = merge_rank_outputs(
            args.out_dir, final_name="outputs.all.jsonl",
            delete_shards=args.delete_shards,
        )
        print(f"[done] merged  -> {merged}")
        print(f"[done] images  -> {img_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()