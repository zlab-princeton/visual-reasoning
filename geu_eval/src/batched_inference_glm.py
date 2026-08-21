#!/usr/bin/env python3
"""
Accelerate multi-GPU batched inference over *preprocessed* samples.jsonl
using GLM-4.6V (Flash/Thinking) via Glm46VForConditionalGeneration.

Aligned with your Qwen script:
- same input/output jsonl schema
- contiguous sharding
- resume support
- batched generation
- rank0 merge into outputs.all.jsonl
- decode generated-only robustly via attention_mask lengths (works with left padding)
"""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import torch
from accelerate import Accelerator
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoProcessor, AutoTokenizer, Glm46VForConditionalGeneration

from prompts import *


# -------------------------
# Prompt builders (same as yours)
# -------------------------

def prompt_chartqapro(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    qtype = (sample.get("meta", {}) or {}).get("question_type", "") or ""
    return build_chartqapro_prompt_template(qtype=qtype, question=q)

def prompt_embspatial(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    options = sample.get("meta", {}).get("answer_options", [])
    return build_embspatial_prompt_template(question=q, options=options)

def prompt_emma(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    options = sample.get("meta", {}).get("options", [])
    return build_emma_prompt_template(question=q, options=options)

def prompt_erqa(sample: Dict[str, Any]) -> str:
    return sample.get("question", "") or ""

def prompt_mathvista(sample: Dict[str, Any]) -> str:
    return sample.get("question", "") or ""

def prompt_realunify(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    option = sample.get("meta", {}).get("option", [])
    return build_realunify_prompt_template(question=q, option=option)

def prompt_robospatial(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return build_robospatial_prompt_template(question=q)

def prompt_rover(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return build_rover_prompt_template(question=q)

def stable_hash(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

def prompt_sat(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    opts = sample.get("meta", {}).get("options", []) or []
    uid = str(sample.get("uid", ""))
    rng = random.Random(stable_hash({"uid": uid, "task": "sat_shuffle"}))
    options = opts[:]
    rng.shuffle(options)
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
    fn = PROMPT_BUILDERS.get(sample.get("benchmark", ""))
    return fn(sample) if fn else (sample.get("question", "") or "")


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

def load_done_uids(out_path: str) -> set:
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
                if uid is not None:
                    done.add(uid)
            except Exception:
                pass
    return done


# -------------------------
# GLM chat prompt + vision_infos
# -------------------------

def build_glm_chat_prompt(processor, images: List[Image.Image], text: str) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                *[{"type": "image", "image": im} for im in images],
                {"type": "text", "text": text},
            ],
        }
    ]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def compute_vision_infos(processor, images: List[Image.Image]) -> Any:
    """
    HF examples often pass vision_infos=[vision_infos].
    Different GLM processors implement this differently; we try common hooks.
    Return None if we can't build it (some processor versions don't need it).
    """
    # Try processor helper (most reliable if present)
    for attr in ["get_vision_infos", "build_vision_infos"]:
        fn = getattr(processor, attr, None)
        if callable(fn):
            try:
                return fn(images)
            except Exception:
                pass

    # Try image_processor helper
    ip = getattr(processor, "image_processor", None)
    for attr in ["get_vision_infos", "build_vision_infos"]:
        fn = getattr(ip, attr, None)
        if callable(fn):
            try:
                return fn(images)
            except Exception:
                pass

    # Fallback: simple size metadata (some implementations accept this)
    try:
        infos = []
        for im in images:
            w, h = im.size
            infos.append({"height": h, "width": w})
        return infos
    except Exception:
        return None

def decode_generated_only(processor, output_ids, input_ids):
    # output_ids: (B, input_padded_len + gen_len)
    # input_ids:  (B, input_padded_len)
    start = input_ids.shape[1]
    gen_only = output_ids[:, start:]
    return processor.batch_decode(gen_only, skip_special_tokens=True, clean_up_tokenization_spaces=False)


# -------------------------
# Records
# -------------------------

@dataclass
class OutRecord:
    uid: str
    benchmark: str
    split: str
    prompt: str
    pred: str
    answer: Optional[str]
    source_images: List[str]
    meta: Dict[str, Any]
    error: Optional[str]
    raw_model_text: Optional[str]


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model", required=True, help="HF id or local path")
    ap.add_argument("--input_jsonl", required=True, help="Path to preprocessed samples.jsonl")
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--top_p", type=float, default=1.0)

    ap.add_argument("--max_images", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--delete_shards", action="store_true")

    args = ap.parse_args()

    accelerator = Accelerator()
    rank = accelerator.process_index
    world = accelerator.num_processes
    device = accelerator.device

    ensure_dir(args.out_dir)
    out_path = os.path.join(args.out_dir, f"outputs.rank{rank}.jsonl")
    done_uids = load_done_uids(out_path) if args.resume else set()
    if done_uids:
        print(f"[rank{rank}] resume: loaded {len(done_uids)} done uids from {out_path}")

    all_samples = load_jsonl(args.input_jsonl)
    shard = shard_contiguous(all_samples, world=world, rank=rank)
    print(f"[rank{rank}] loaded {len(all_samples)} total, shard {len(shard)} (world={world})")

    # Tokenizer: HF warning suggested fix_mistral_regex=True (harmless if not needed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    processor = AutoProcessor.from_pretrained(args.model, padding_side="left")
    if hasattr(processor, "tokenizer"):
        processor.tokenizer = tokenizer

    model = Glm46VForConditionalGeneration.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    ).to(device)
    model.eval()

    do_sample = args.temperature > 0
    gen_kwargs = dict(
        max_new_tokens=args.max_tokens,
        do_sample=do_sample,
        temperature=args.temperature if do_sample else None,
        top_p=args.top_p if do_sample else None,
        use_cache=True,
    )
    gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}

    n_written = 0
    n_skipped = 0
    buf: List[Dict[str, Any]] = []

    pbar = tqdm(
        total=len(shard),
        desc=f"[rank{rank}] infer",
        disable=not accelerator.is_local_main_process,
        dynamic_ncols=True,
    )

    def flush_batch(batch: List[Dict[str, Any]], f):
        nonlocal n_written

        prompts: List[str] = []
        images_batch: List[List[Image.Image]] = []
        vision_infos_batch: List[Any] = []
        ok_items: List[Dict[str, Any]] = []

        for s in batch:
            uid = str(s.get("uid", ""))
            if args.resume and uid in done_uids:
                continue

            img_paths = (s.get("source_images", []) or [])[: args.max_images]
            try:
                imgs = [to_pil(p) for p in img_paths]
            except Exception as e:
                rec = OutRecord(
                    uid=uid,
                    benchmark=str(s.get("benchmark", "")),
                    split=str(s.get("split", "")),
                    prompt="",
                    pred="",
                    answer=s.get("answer", None),
                    source_images=img_paths,
                    meta=s.get("meta", {}) or {},
                    error=f"image_load_failed: {repr(e)}",
                    raw_model_text=None,
                )
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
                n_written += 1
                continue

            text = build_eval_prompt(s)
            chat = build_glm_chat_prompt(processor, imgs, text)
            vision_infos = compute_vision_infos(processor, imgs)

            prompts.append(chat)
            images_batch.append(imgs)
            vision_infos_batch.append(vision_infos)
            ok_items.append(s)

        if not ok_items:
            return

        proc_kwargs = dict(
            text=prompts,
            images=images_batch,
            return_tensors="pt",
            padding=True,
        )
        # only pass if we have something meaningful
        if any(v is not None for v in vision_infos_batch):
            proc_kwargs["vision_infos"] = vision_infos_batch

        inputs = processor(**proc_kwargs)

        # Some GLM implementations include token_type_ids but model may not accept it
        if isinstance(inputs, dict) and "token_type_ids" in inputs:
            inputs.pop("token_type_ids", None)

        inputs = {k: v.to(device) for k, v in inputs.items()}

        try:
            with torch.no_grad():
                output_ids = model.generate(**inputs, **gen_kwargs)
            decoded = decode_generated_only(processor, output_ids, inputs["input_ids"])
        except Exception as e:
            for s in ok_items:
                rec = OutRecord(
                    uid=str(s.get("uid", "")),
                    benchmark=str(s.get("benchmark", "")),
                    split=str(s.get("split", "")),
                    prompt=build_eval_prompt(s),
                    pred="",
                    answer=s.get("answer", None),
                    source_images=s.get("source_images", []) or [],
                    meta=s.get("meta", {}) or {},
                    error=f"generate_failed: {repr(e)}",
                    raw_model_text=None,
                )
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
                n_written += 1
            return

        for s, raw_out in zip(ok_items, decoded):
            rec = OutRecord(
                uid=str(s.get("uid", "")),
                benchmark=str(s.get("benchmark", "")),
                split=str(s.get("split", "")),
                prompt=build_eval_prompt(s),
                pred=(raw_out or "").strip(),
                answer=s.get("answer", None),
                source_images=s.get("source_images", []) or [],
                meta=s.get("meta", {}) or {},
                error=None,
                raw_model_text=raw_out,
            )
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            n_written += 1

    with open(out_path, "a", encoding="utf-8") as f:
        for s in shard:
            pbar.update(1)

            uid = str(s.get("uid", ""))
            if args.resume and uid in done_uids:
                n_skipped += 1
                if accelerator.is_local_main_process:
                    pbar.set_postfix(wrote=n_written, skipped=n_skipped, buf=len(buf))
                continue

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

    print(f"[rank{rank}] wrote={n_written} skipped={n_skipped} out={out_path}")


if __name__ == "__main__":
    main()
