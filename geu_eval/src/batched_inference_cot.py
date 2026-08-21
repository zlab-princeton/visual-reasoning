#!/usr/bin/env python3
"""
Accelerate multi-GPU batched inference over *preprocessed* samples.jsonl.

Input jsonl format (your normalized dataset):
{
  "uid": "....",
  "benchmark": "ChartQAPro",
  "split": "test",
  "question": "...",          # can be raw question or evaluation_prompt depending on dataset
  "answer": "...",            # GT label (optional for inference)
  "source_images": ["..."],   # local image paths dumped in preprocess stage
  "meta": {...}               # any extra metadata; may include options, etc.
}

Outputs:
- out_dir/outputs.rank{rank}.jsonl
- out_dir/outputs.all.jsonl (rank0 merges)
"""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import time
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from accelerate import Accelerator
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoModelForVision2Seq, AutoProcessor

from prompts import *
# keep your existing import




# -------------------------
# Utils
# -------------------------

def prompt_chartqapro(sample: Dict[str, Any]) -> str:
    """
    sample is a row from samples.jsonl:
      sample["question"] is raw question text (we saved that in preprocess)
      sample["meta"]["question_type"] has qtype (we saved in preprocess)
    """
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
    q = sample.get("question", "") or ""
    return q

def prompt_mathvista(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return q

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

def prompt_sat(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    options = sample.get("meta", {}).get("options", [])
    #random shuffle the options to avoid position bias
    options = random.sample(options, len(options))
    return build_sat_prompt_template(question=q, options=options)
   
def prompt_visualogic(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return build_visualogic_prompt_template(question=q)

def prompt_visualpuzzles(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return build_visualpuzzles_prompt_template(question=q)
    
def prompt_vstar(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return q

    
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
    # contiguous sharding like datasets.shard(contiguous=True)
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
    # for preprocessed jsonl we mostly have file paths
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


def safe_uid(uid: str) -> str:
    uid = str(uid)
    uid = re.sub(r"[^a-zA-Z0-9._-]+", "_", uid)
    return uid[:200]


def stable_hash(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


# -------------------------
# Prompt builders
# -------------------------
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


# -------------------------
# COT formatting instruction
# -------------------------
COT_INSTRUCTION = (
    "Please reason step by step before answering.\n"
    "Output format MUST be:\n"
    "<think>\n"
    "your reasoning\n"
    "</think>\n"
    "<answer>\n"
    "final answer only\n"
    "</answer>\n"
    "Do not put any extra text outside <think> and <answer>.\n"
)


def build_eval_prompt(sample: Dict[str, Any]) -> str:
    """
    Default: if a benchmark doesn't have a special builder yet, just use sample["question"].
    """
    bmk = sample.get("benchmark", "")
    fn = PROMPT_BUILDERS.get(bmk, None)
    if fn is not None:
        return fn(sample)
    return sample.get("question", "") or ""


def build_qwen_chat_prompt(processor, images: List[Image.Image], text: str) -> str:
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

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
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    
def decode_generated_only(processor, output_ids, inputs):
    # outputs.sequences if you use return_dict_in_generate=True, else output_ids directly
    seq = output_ids
    prompt_len = inputs["input_ids"].shape[1]  # IMPORTANT: padded length
    gen_ids = seq[:, prompt_len:]
    return processor.batch_decode(gen_ids, skip_special_tokens=True)


# def decode_generated_only(processor, output_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[str]:
#     """
#     Decode ONLY newly generated tokens (not prompt).
#     """
#     in_lens = attention_mask.sum(dim=1).tolist()
#     gen_only_ids = []
#     for i in range(output_ids.size(0)):
#         start = min(int(in_lens[i]), output_ids.size(1))
#         gen_only_ids.append(output_ids[i, start:])
#     return processor.batch_decode(gen_only_ids, skip_special_tokens=True)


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

    # optional GT if you want it in outputs (handy for evaluation later)
    answer: Optional[str]

    source_images: List[str]
    meta: Dict[str, Any]

    error: Optional[str]
    raw_model_text: Optional[str]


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
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model", required=True, help="HF id or local path")
    ap.add_argument("--input_jsonl", required=True, help="Path to preprocessed samples.jsonl")
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0)

    ap.add_argument("--max_images", type=int, default=8, help="Cap loaded images per sample")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--delete_shards", action="store_true")

    # if you want to store extra stuff later, keep this stable now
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

    # load samples.jsonl
    all_samples = load_jsonl(args.input_jsonl)

    # shard contiguously across ranks
    shard = shard_contiguous(all_samples, world=world, rank=rank)
    print(f"[rank{rank}] loaded {len(all_samples)} total, shard {len(shard)} (world={world})")

    # model
    #init with left padding
    # processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, padding_side="left")
    model = AutoModelForVision2Seq.from_pretrained(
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

        # build per-sample images + prompts
        prompts: List[str] = []
        images_batch: List[List[Image.Image]] = []
        ok_items: List[Dict[str, Any]] = []

        for s in batch:
            uid = s.get("uid", "")
            if args.resume and uid in done_uids:
                continue

            # load images
            img_paths = s.get("source_images", []) or []
            img_paths = img_paths[: args.max_images]
            try:
                imgs = [to_pil(p) for p in img_paths]
            except Exception as e:
                rec = OutRecord(
                    uid=str(uid),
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
            text = f"{text}\n{COT_INSTRUCTION}"
            chat = build_qwen_chat_prompt(processor, imgs, text)

            # print(f"[rank{rank}] uid={uid} prompt={chat}... images={len(imgs)}")
            
            # exit()
            prompts.append(chat)
            images_batch.append(imgs)
            ok_items.append(s)

        if not ok_items:
            return

        inputs = processor(
            text=prompts,
            images=images_batch,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        try:
            with torch.no_grad():
                output_ids = model.generate(**inputs, **gen_kwargs)
            decoded = decode_generated_only(processor, output_ids, inputs)
            # decoded = decode_generated_only(processor, output_ids, inputs["attention_mask"])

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

        # write results
        for s, raw_out in zip(ok_items, decoded):
            uid = str(s.get("uid", ""))
            rec = OutRecord(
                uid=uid,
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

            uid = s.get("uid", "")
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
