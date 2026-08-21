#!/usr/bin/env python3
"""
Interleaved (2-turn) GLM VLM + Img2Img pipeline, batched + multi-GPU (accelerate).

Behavior (same as your Qwen interleave):
- If ONLY ONE source image:
    planner GLM sees [img0] + question -> gen_hint
    generator (SD3.5 / FLUX) uses img0 as init + gen_hint -> helper image
    final GLM sees [img0, helper?] -> answer
- If MULTIPLE source images:
    planner GLM sees [img0, img1, ...] + question -> gen_hint
    generator uses ONLY img0 as init + gen_hint -> helper image
    (planner prompt explicitly says helper is based on editing/using the FIRST image)
    final GLM sees [all original imgs, helper?] -> answer

Input jsonl format:
{
  "uid": "....",
  "benchmark": "...",
  "split": "...",
  "question": "...",
  "answer": "...",            # optional
  "source_images": ["..."],   # local image paths
  "meta": {...}
}

Outputs (per-rank):
  out_dir/outputs.rank{rank}.jsonl
Merged:
  out_dir/outputs.all.jsonl

Generated helper images:
  out_dir/images/{uid}__s{sample_idx:02d}.png
"""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import random
import inspect
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from accelerate import Accelerator
from PIL import Image
from tqdm.auto import tqdm

from transformers import AutoProcessor

# Follow your GLM inference style: prefer the model-specific THUDM class.
# (Many THUDM GLM vision repos expose Glm46VForConditionalGeneration via trust_remote_code.)
_GLM_CLASS = None
_GLM_CLASS_NAME = None
for _name in [
    "Glm46VForConditionalGeneration",
    "Glm4vForConditionalGeneration",
    "GLM4VForConditionalGeneration",
    "GlmVForConditionalGeneration",
]:
    try:
        # transformers might not export it; some repos inject via trust_remote_code,
        # but import may still work depending on installed package.
        _mod = __import__("transformers", fromlist=[_name])
        _cls = getattr(_mod, _name, None)
        if _cls is not None:
            _GLM_CLASS = _cls
            _GLM_CLASS_NAME = _name
            break
    except Exception:
        pass

# last-resort fallback (still follows your "glm inference file" spirit of using causal LM)
from transformers import AutoModelForCausalLM

from diffusers import StableDiffusion3Img2ImgPipeline
from diffusers import FluxKontextPipeline

from prompts import *  # your existing templates


# -------------------------
# Prompt builders
# -------------------------

def prompt_chartqapro(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    qtype = (sample.get("meta", {}) or {}).get("question_type", "") or ""
    return build_chartqapro_prompt_template(qtype=qtype, question=q)

def prompt_embspatial(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    options = (sample.get("meta", {}) or {}).get("answer_options", [])
    return build_embspatial_prompt_template(question=q, options=options)

def prompt_emma(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    options = (sample.get("meta", {}) or {}).get("options", [])
    return build_emma_prompt_template(question=q, options=options)

def prompt_erqa(sample: Dict[str, Any]) -> str:
    return sample.get("question", "") or ""

def prompt_mathvista(sample: Dict[str, Any]) -> str:
    return sample.get("question", "") or ""

def prompt_realunify(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    option = (sample.get("meta", {}) or {}).get("option", [])
    return build_realunify_prompt_template(question=q, option=option)

def prompt_robospatial(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return build_robospatial_prompt_template(question=q)

def prompt_rover(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return build_rover_prompt_template(question=q)

def prompt_sat(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    options = (sample.get("meta", {}) or {}).get("options", [])
    options = random.sample(options, len(options)) if options else options
    return build_sat_prompt_template(question=q, options=options)

def prompt_visualogic(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return build_visualogic_prompt_template(question=q)

def prompt_visualpuzzles(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return build_visualpuzzles_prompt_template(question=q)

def prompt_vstar(sample: Dict[str, Any]) -> str:
    return sample.get("question", "") or ""


PROMPT_BUILDERS = {
    "ChartQAPro": prompt_chartqapro,
    "EmbSpatial": prompt_embspatial,
    "VSTAR": prompt_vstar,
    "ROVER": prompt_rover,
    "EMMA_CHEMISTRY": prompt_emma,
    "EMMA_MATH": prompt_emma,
    "EMMA_PHYSICS": prompt_emma,
    "EMMA_CODING": prompt_emma,
    "ERQA": prompt_erqa,
    "MathVista": prompt_mathvista,
    "RealUnify": prompt_realunify,
    "RoboSpatial": prompt_robospatial,
    "SAT": prompt_sat,
    "VisualLogic": prompt_visualogic,
    "VisualPuzzles": prompt_visualpuzzles,
}

def build_eval_prompt(sample: Dict[str, Any]) -> str:
    bmk = sample.get("benchmark", "")
    fn = PROMPT_BUILDERS.get(bmk, None)
    if fn is not None:
        return fn(sample)
    return sample.get("question", "") or ""


# -------------------------
# Utils
# -------------------------

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def shard_contiguous(items: List[Any], world: int, rank: int) -> List[Any]:
    n = len(items)
    per = (n + world - 1) // world
    s = rank * per
    e = min(n, s + per)
    return items[s:e]

def merge_rank_outputs(out_dir: str, final_name: str = "outputs.all.jsonl", delete_shards: bool = True) -> str:
    merged_path = os.path.join(out_dir, final_name)
    shard_paths = sorted(
        os.path.join(out_dir, fn)
        for fn in os.listdir(out_dir)
        if fn.startswith("outputs.rank") and fn.endswith(".jsonl")
    )
    tmp_path = merged_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as w:
        for sp in shard_paths:
            with open(sp, "r", encoding="utf-8") as r:
                shutil.copyfileobj(r, w)
    os.replace(tmp_path, merged_path)

    if delete_shards:
        for sp in shard_paths:
            try:
                os.remove(sp)
            except OSError:
                pass

    return merged_path

def to_pil(path_or_any) -> Image.Image:
    if isinstance(path_or_any, Image.Image):
        return path_or_any.convert("RGB")
    if isinstance(path_or_any, (bytes, bytearray)):
        return Image.open(io.BytesIO(path_or_any)).convert("RGB")
    if isinstance(path_or_any, str):
        return Image.open(path_or_any).convert("RGB")
    if isinstance(path_or_any, dict):
        if "path" in path_or_any and path_or_any["path"]:
            return Image.open(path_or_any["path"]).convert("RGB")
        if "bytes" in path_or_any and path_or_any["bytes"] is not None:
            return Image.open(io.BytesIO(path_or_any["bytes"])).convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(path_or_any)}")

def stable_int_seed(key: str, mod: int = 2**31 - 1) -> int:
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(h[:8], 16) % mod

def safe_uid(uid: str) -> str:
    uid = str(uid)
    uid = re.sub(r"[^a-zA-Z0-9._-]+", "_", uid)
    return uid[:200]

def load_done_pairs(out_path: str) -> set:
    """Resume key is (uid, sample_idx)."""
    done = set()
    if not os.path.exists(out_path):
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                uid = obj.get("uid", None)
                sidx = obj.get("sample_idx", 0)
                if uid is not None:
                    done.add((str(uid), int(sidx)))
            except Exception:
                pass
    return done

def load_source_images(sample: Dict[str, Any], max_images: int) -> Tuple[List[str], List[Image.Image]]:
    """
    Load up to max_images from sample["source_images"].
    Returns (paths, images) with any missing/bad paths skipped.
    """
    paths = (sample.get("source_images", []) or [])[: max(1, max_images)]
    out_paths, out_imgs = [], []
    for p in paths:
        if not p or not os.path.exists(str(p)):
            continue
        try:
            out_imgs.append(to_pil(str(p)))
            out_paths.append(str(p))
        except Exception:
            continue
    return out_paths, out_imgs


# -------------------------
# GLM chat + encode/decode helpers
# -------------------------

def build_glm_chat_prompt(processor, images: List[Image.Image], text: str) -> str:
    messages = [
        {"role": "user", "content": [*[{"type": "image", "image": im} for im in images], {"type": "text", "text": text}]}
    ]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def _get_tokenizer(processor):
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        return processor.tokenizer
    if hasattr(processor, "tokenizer_fast") and processor.tokenizer_fast is not None:
        return processor.tokenizer_fast
    return processor

def decode_generated_only(processor, output_ids, inputs):
    """
    Match your Qwen-style slicing: decode ONLY newly generated tokens after padded prompt.
    """
    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = output_ids[:, prompt_len:]
    tok = _get_tokenizer(processor)
    if hasattr(tok, "batch_decode"):
        return tok.batch_decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return [tok.decode(row, skip_special_tokens=True) for row in gen_ids]

def processor_call(processor, texts: List[str], images: List[List[Image.Image]], padding: bool = True):
    """
    Try common GLM processor signatures. Some GLM repos require `vision_infos`.
    """
    # Most common
    try:
        return processor(text=texts, images=images, return_tensors="pt", padding=padding)
    except TypeError:
        pass

    # Alternate positional
    try:
        return processor(texts, images=images, return_tensors="pt", padding=padding)
    except TypeError:
        pass

    # Try vision_infos if required by this processor
    try:
        sig = inspect.signature(processor.__call__)
        if "vision_infos" in sig.parameters:
            # best-effort: some GLM image processors return vision_infos
            vision_infos = []
            if hasattr(processor, "image_processor"):
                for img_list in images:
                    try:
                        out = processor.image_processor(img_list, return_tensors="pt")
                        vi = out.get("vision_infos", None) if isinstance(out, dict) else None
                    except Exception:
                        vi = None
                    vision_infos.append(vi)
            else:
                vision_infos = [None] * len(images)

            return processor(
                text=texts,
                images=images,
                vision_infos=vision_infos,
                return_tensors="pt",
                padding=padding,
            )
    except Exception:
        pass

    raise RuntimeError("processor_call() failed: GLM processor signature mismatch. Paste your working glm inputs=processor(...) line and I’ll match it exactly.")


# -------------------------
# Planner parsing
# -------------------------

def parse_hint(text: str) -> str:
    if text is None:
        return ""
    t = text.strip()
    if not t:
        return ""
    low = t.lower()
    if low in {"none", "no", "n/a", "empty", "null"}:
        return ""
    t = re.sub(r"\s+", " ", t).strip()
    return t[:400]


# -------------------------
# Generator calls (SD3.5 / FLUX)
# -------------------------

def gen_sd35_batch(
    pipe: StableDiffusion3Img2ImgPipeline,
    init_images: List[Image.Image],
    hints: List[str],
    negs: List[str],
    gens: List[torch.Generator],
    steps: int,
    strength: float,
    guidance: float,
    short_prompt: str,
    use_t5: bool,
    max_sequence_length: int,
):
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
        ).images
    else:
        return pipe(
            prompt=hints,
            negative_prompt=negs,
            image=init_images,
            strength=strength,
            guidance_scale=guidance,
            num_inference_steps=steps,
            generator=gens,
            max_sequence_length=max_sequence_length,
        ).images

def _safe_flux_call(pipe, **kwargs):
    try:
        return pipe(**kwargs)
    except TypeError:
        pass
    for k in ["num_inference_steps", "generator", "negative_prompt", "true_cfg_scale", "prompt_2", "negative_prompt_2"]:
        if k in kwargs:
            kw2 = dict(kwargs)
            kw2.pop(k, None)
            try:
                return pipe(**kw2)
            except TypeError:
                continue
    kw_min = {k: kwargs[k] for k in ["image", "prompt", "guidance_scale"] if k in kwargs}
    return pipe(**kw_min)

def gen_flux_batch(
    pipe: FluxKontextPipeline,
    init_images: List[Image.Image],
    hints: List[str],
    negs: List[str],
    gens: List[torch.Generator],
    steps: int,
    guidance: float,
    true_cfg_scale: float,
    use_t5: bool = False,
):
    if use_t5:
        empty = [""] * len(hints)
        out = _safe_flux_call(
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
        )
        return out.images

    out = _safe_flux_call(
        pipe,
        image=init_images,
        prompt_2=hints,
        guidance_scale=guidance,
        true_cfg_scale=true_cfg_scale,
        num_inference_steps=steps,
        generator=gens,
        negative_prompt=negs,
    )
    return out.images


# -------------------------
# Records
# -------------------------

@dataclass
class OutRecord:
    uid: str
    sample_idx: int
    benchmark: str
    split: str

    # planner output
    need_image: bool
    gen_hint: str

    # final
    eval_prompt: str
    pred: str
    answer: Optional[str]

    # images
    source_images: List[str]         # all originals given to VLM
    gen_init_image: Optional[str]    # ALWAYS first image path (if exists)
    output_image: Optional[str]      # helper image path (if generated)

    # debug/meta
    meta: Dict[str, Any]
    error: Optional[str]
    raw_planner_text: Optional[str]
    raw_model_text: Optional[str]


# -------------------------
# Model loader (GLM style)
# -------------------------

def load_glm_vlm(model_id: str, torch_dtype, device):
    """
    Follow your GLM inference: load the model-specific class if available; otherwise AutoModelForCausalLM.
    """
    if _GLM_CLASS is not None:
        m = _GLM_CLASS.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        ).to(device)
        return m

    # Fallback (still trust_remote_code)
    m = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
    ).to(device)
    return m


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()

    # GLM VLM
    ap.add_argument("--vlm", required=True)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--max_tokens_plan", type=int, default=128)
    ap.add_argument("--max_tokens_final", type=int, default=256)

    # Data
    ap.add_argument("--input_jsonl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_images", type=int, default=10)

    # Generator
    ap.add_argument("--gen_backend", type=str, default="sd3.5", choices=["sd3.5", "flux"])
    ap.add_argument("--gen_model", required=True)
    ap.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16"])

    # SD3.5 args
    ap.add_argument("--sd35_steps", type=int, default=28)
    ap.add_argument("--sd35_strength", type=float, default=0.6)
    ap.add_argument("--sd35_guidance", type=float, default=5.0)
    ap.add_argument("--sd35_use_t5", action="store_true")
    ap.add_argument("--sd35_short_prompt", type=str, default="edit only, preserve composition")
    ap.add_argument("--sd35_max_sequence_length", type=int, default=512)

    # FLUX args
    ap.add_argument("--flux_steps", type=int, default=28)
    ap.add_argument("--flux_guidance", type=float, default=2.5)
    ap.add_argument("--flux_true_cfg_scale", type=float, default=1.0)
    ap.add_argument("--flux_use_t5", action="store_true")

    # Control
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--seed_base", type=int, default=1234)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--delete_shards", action="store_true")

    args = ap.parse_args()

    accelerator = Accelerator()
    rank = accelerator.process_index
    world = accelerator.num_processes
    device = accelerator.device

    ensure_dir(args.out_dir)
    img_dir = os.path.join(args.out_dir, "images")
    ensure_dir(img_dir)

    out_path = os.path.join(args.out_dir, f"outputs.rank{rank}.jsonl")
    done_pairs = load_done_pairs(out_path) if args.resume else set()
    if done_pairs:
        print(f"[rank{rank}] resume: loaded {len(done_pairs)} done (uid,sidx) pairs from {out_path}")

    # Load data
    all_samples = load_jsonl(args.input_jsonl)
    shard = shard_contiguous(all_samples, world=world, rank=rank)
    print(f"[rank{rank}] loaded total={len(all_samples)} shard={len(shard)} world={world}")

    # GLM VLM (follow your inference style)
    processor = AutoProcessor.from_pretrained(args.vlm, trust_remote_code=True)

    # set padding_side like your qwen script (safe on tokenizer)
    try:
        tok = _get_tokenizer(processor)
        if hasattr(tok, "padding_side"):
            tok.padding_side = "left"
    except Exception:
        pass

    vlm_dtype = torch.bfloat16 if (torch.cuda.is_available() and args.dtype == "bf16") else torch.float16
    vlm = load_glm_vlm(args.vlm, torch_dtype=vlm_dtype, device=device)
    vlm.eval()

    if accelerator.is_local_main_process:
        if _GLM_CLASS_NAME:
            print(f"[info] loaded GLM class: {_GLM_CLASS_NAME}")
        else:
            print("[info] loaded GLM via AutoModelForCausalLM (fallback)")

    # Generator
    gen_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    if args.gen_backend == "sd3.5":
        gen_pipe = StableDiffusion3Img2ImgPipeline.from_pretrained(args.gen_model, torch_dtype=gen_dtype).to(device)
        gen_pipe.set_progress_bar_config(disable=True)
    else:
        gen_pipe = FluxKontextPipeline.from_pretrained(args.gen_model, torch_dtype=gen_dtype).to(device)

    # Prompts (planner prompt updated for "first image is editable init")
    planner_instruction = (
        "You will be given a question and one or more input images. Do NOT answer the question yet.\n"
        "An external tool can generate ONE helper image, but it can ONLY take the FIRST image as the init image.\n"
        "So your instruction must describe how to edit the FIRST image into a helper image.\n"
        "If there are multiple images, you may use them as reference, but the helper must be generated from the FIRST image.\n"
        "Write a SHORT instruction for generating the helper image.\n"
        "Return ONLY the instruction text.\n\n"
    )

    helper_policy = (
        "You will see (A) the ORIGINAL input image(s) and (B) an OPTIONAL GENERATED helper image.\n"
        "Answer using evidence from all provided image(s).\n"
    )

    n_written, n_skipped = 0, 0
    buf: List[Dict[str, Any]] = []

    pbar = tqdm(
        total=len(shard),
        desc=f"[rank{rank}] interleave2turn_glm",
        disable=not accelerator.is_local_main_process,
        dynamic_ncols=True,
    )

    def flush_batch(batch: List[Dict[str, Any]], f):
        nonlocal n_written, n_skipped

        expanded: List[Tuple[Dict[str, Any], int]] = []
        for s in batch:
            uid = safe_uid(s.get("uid", ""))
            for sidx in range(args.num_samples):
                if args.resume and ((uid, sidx) in done_pairs):
                    n_skipped += 1
                    continue
                expanded.append((s, sidx))

        if not expanded:
            return

        # -------------------
        # Turn 1: planner (GLM sees ALL images)
        # -------------------
        plan_prompts: List[str] = []
        plan_images_batch: List[List[Image.Image]] = []
        plan_items: List[Tuple[Dict[str, Any], int]] = []

        src_paths_all: List[List[str]] = []
        imgs_all: List[List[Image.Image]] = []

        init_img0: List[Optional[Image.Image]] = []
        init_path0: List[Optional[str]] = []

        for s, sidx in expanded:
            uid = safe_uid(s.get("uid", ""))

            paths, imgs = load_source_images(s, max_images=args.max_images)
            if not imgs:
                rec = OutRecord(
                    uid=uid,
                    sample_idx=sidx,
                    benchmark=str(s.get("benchmark", "")),
                    split=str(s.get("split", "")),
                    need_image=False,
                    gen_hint="",
                    eval_prompt=build_eval_prompt(s),
                    pred="",
                    answer=s.get("answer", None),
                    source_images=paths,
                    gen_init_image=None,
                    output_image=None,
                    meta=s.get("meta", {}) or {},
                    error="missing_all_source_images",
                    raw_planner_text=None,
                    raw_model_text=None,
                )
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
                n_written += 1
                continue

            # generator init is ALWAYS first image
            img0 = imgs[0]
            path0 = paths[0] if paths else None

            qtext = build_eval_prompt(s)
            plan_text = planner_instruction + qtext
            chat = build_glm_chat_prompt(processor, imgs, plan_text)

            plan_prompts.append(chat)
            plan_images_batch.append(imgs)
            plan_items.append((s, sidx))

            src_paths_all.append(paths)
            imgs_all.append(imgs)
            init_img0.append(img0)
            init_path0.append(path0)

        if not plan_items:
            return

        plan_inputs = processor_call(processor, plan_prompts, plan_images_batch, padding=True)
        plan_inputs = {k: v.to(device) for k, v in plan_inputs.items()}

        try:
            with torch.no_grad():
                plan_out_ids = vlm.generate(
                    **plan_inputs,
                    max_new_tokens=args.max_tokens_plan,
                    do_sample=False,
                    use_cache=True,
                )
            plan_decoded = decode_generated_only(processor, plan_out_ids, plan_inputs)
        except Exception as e:
            for (s, sidx), paths in zip(plan_items, src_paths_all):
                uid = safe_uid(s.get("uid", ""))
                rec = OutRecord(
                    uid=uid,
                    sample_idx=sidx,
                    benchmark=str(s.get("benchmark", "")),
                    split=str(s.get("split", "")),
                    need_image=False,
                    gen_hint="",
                    eval_prompt=build_eval_prompt(s),
                    pred="",
                    answer=s.get("answer", None),
                    source_images=paths,
                    gen_init_image=paths[0] if paths else None,
                    output_image=None,
                    meta=s.get("meta", {}) or {},
                    error=f"planner_generate_failed: {repr(e)}",
                    raw_planner_text=None,
                    raw_model_text=None,
                )
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
                n_written += 1
            return

        hints = [parse_hint(t) for t in plan_decoded]

        # -------------------
        # Tool: generator (ONLY img0 as init)
        # -------------------
        helper_imgs: List[Optional[Image.Image]] = [None] * len(plan_items)
        helper_paths: List[Optional[str]] = [None] * len(plan_items)
        tool_errs: List[Optional[str]] = [None] * len(plan_items)

        gen_idx = [i for i, h in enumerate(hints) if h]
        if gen_idx:
            init_images = [init_img0[i] for i in gen_idx]
            gen_hints = [hints[i] for i in gen_idx]
            gen_negs = [""] * len(gen_idx)

            gen_gens = []
            for i in gen_idx:
                s, sidx = plan_items[i]
                uid = safe_uid(s.get("uid", ""))
                seed = args.seed_base + stable_int_seed(f"{uid}::s{sidx}")
                gen_gens.append(torch.Generator(device=str(device)).manual_seed(int(seed)))

            try:
                if args.gen_backend == "sd3.5":
                    out_imgs = gen_sd35_batch(
                        gen_pipe,
                        init_images=init_images,
                        hints=gen_hints,
                        negs=gen_negs,
                        gens=gen_gens,
                        steps=args.sd35_steps,
                        strength=args.sd35_strength,
                        guidance=args.sd35_guidance,
                        short_prompt=args.sd35_short_prompt,
                        use_t5=args.sd35_use_t5,
                        max_sequence_length=args.sd35_max_sequence_length,
                    )
                else:
                    out_imgs = gen_flux_batch(
                        gen_pipe,
                        init_images=init_images,
                        hints=gen_hints,
                        negs=gen_negs,
                        gens=gen_gens,
                        steps=args.flux_steps,
                        guidance=args.flux_guidance,
                        true_cfg_scale=args.flux_true_cfg_scale,
                        use_t5=args.flux_use_t5,
                    )

                for k, i in enumerate(gen_idx):
                    s, sidx = plan_items[i]
                    uid = safe_uid(s.get("uid", ""))
                    out_name = f"{uid}__s{sidx:02d}.png"
                    out_path_img = os.path.join(img_dir, out_name)
                    try:
                        out_imgs[k].save(out_path_img)
                        helper_imgs[i] = out_imgs[k]
                        helper_paths[i] = out_path_img
                    except Exception as e:
                        tool_errs[i] = f"helper_save_failed: {repr(e)}"

            except Exception as e:
                for i in gen_idx:
                    tool_errs[i] = f"gen_failed: {repr(e)}"

        # -------------------
        # Turn 2: final (GLM sees ALL originals + optional helper)
        # -------------------
        final_outputs: List[str] = [""] * len(plan_items)
        final_raw: List[Optional[str]] = [None] * len(plan_items)
        final_errs: List[Optional[str]] = [None] * len(plan_items)

        def run_final(sub_indices: List[int], use_helper: bool):
            if not sub_indices:
                return
            prompts, images_batch, sub_map = [], [], []

            for i in sub_indices:
                s, sidx = plan_items[i]
                imgs = imgs_all[i]
                qtext = build_eval_prompt(s)

                if use_helper and helper_imgs[i] is not None:
                    text = qtext + "\n\n" + helper_policy + "\nReturn only the final answer."
                    imgs2 = imgs + [helper_imgs[i]]
                else:
                    text = qtext + "\n\nReturn only the final answer."
                    imgs2 = imgs

                chat = build_glm_chat_prompt(processor, imgs2, text)
                prompts.append(chat)
                images_batch.append(imgs2)
                sub_map.append(i)

            fin_inputs = processor_call(processor, prompts, images_batch, padding=True)
            fin_inputs = {k: v.to(device) for k, v in fin_inputs.items()}

            with torch.no_grad():
                fin_out_ids = vlm.generate(
                    **fin_inputs,
                    max_new_tokens=args.max_tokens_final,
                    do_sample=False,
                    use_cache=True,
                )
            fin_decoded = decode_generated_only(processor, fin_out_ids, fin_inputs)

            for i, raw in zip(sub_map, fin_decoded):
                final_raw[i] = raw
                final_outputs[i] = (raw or "").strip()

        idx_with = [i for i, h in enumerate(hints) if h and helper_imgs[i] is not None and tool_errs[i] is None]
        idx_without = [i for i in range(len(plan_items)) if i not in idx_with]

        try:
            run_final(idx_with, use_helper=True)
            run_final(idx_without, use_helper=False)
        except Exception as e:
            for i in range(len(plan_items)):
                if not final_outputs[i]:
                    final_errs[i] = f"final_generate_failed: {repr(e)}"

        # -------------------
        # Write records
        # -------------------
        for i, ((s, sidx), raw_plan) in enumerate(zip(plan_items, plan_decoded)):
            uid = safe_uid(s.get("uid", ""))
            hint = hints[i]
            need_image = bool(hint)

            err = None
            if tool_errs[i]:
                err = tool_errs[i]
            elif final_errs[i]:
                err = final_errs[i]
            elif not final_outputs[i]:
                err = "empty_final_output"

            rec = OutRecord(
                uid=uid,
                sample_idx=int(sidx),
                benchmark=str(s.get("benchmark", "")),
                split=str(s.get("split", "")),
                need_image=need_image,
                gen_hint=hint,
                eval_prompt=build_eval_prompt(s),
                pred=final_outputs[i],
                answer=s.get("answer", None),
                source_images=src_paths_all[i],
                gen_init_image=init_path0[i],
                output_image=helper_paths[i],
                meta=s.get("meta", {}) or {},
                error=err,
                raw_planner_text=raw_plan,
                raw_model_text=final_raw[i],
            )
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            n_written += 1

    # main loop
    with open(out_path, "a", encoding="utf-8") as f:
        for s in shard:
            pbar.update(1)
            buf.append(s)
            if len(buf) >= args.batch_size:
                flush_batch(buf, f)
                f.flush()
                buf = []
            if accelerator.is_local_main_process and (len(buf) == 0 or len(buf) == 1):
                pbar.set_postfix(wrote=n_written, skipped=n_skipped, buf=len(buf))

        if buf:
            flush_batch(buf, f)
            f.flush()
            buf = []

    if accelerator.is_local_main_process:
        pbar.close()

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        merged = merge_rank_outputs(args.out_dir, final_name="outputs.all.jsonl", delete_shards=args.delete_shards)
        print(f"[done] world={world} merged={merged}")
        print(f"[done] images_dir={os.path.join(args.out_dir,'images')}")

    print(f"[rank{rank}] wrote={n_written} skipped={n_skipped} out={out_path}")


if __name__ == "__main__":
    main()
