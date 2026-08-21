#!/usr/bin/env python3
"""
Interleaved (2-turn) VLM + Nano-Banana (Gemini image) helper generation, batched + multi-GPU (accelerate).

Per sample:
  Turn-1 (planner VLM): ALL original images + eval prompt -> SHORT gen_hint (empty => no helper)
  Tool (Nano-Banana):   generate helper image from [gen_hint, ALL original images]
  Turn-2 (same VLM):    answer from [ALL original images, helper image] (or originals only)

Input jsonl (preprocessed samples.jsonl):
{
  "uid": "....",
  "benchmark": "...",
  "split": "...",
  "question": "...",
  "answer": "...",            # optional
  "source_images": ["..."],   # local image paths
  "meta": {...}
}

Outputs:
  out_dir/outputs.rank{rank}.jsonl
  out_dir/outputs.all.jsonl (rank0 merges)
Images:
  out_dir/images/{uid}__s{sample_idx:02d}.png  (helper images only)
"""

import argparse
import hashlib
import io
import json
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
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoModelForVision2Seq, AutoProcessor

from google import genai

from prompts import *  # noqa: F403, F401


# -------------------------
# Prompt builders (same mapping as your base inference)
# -------------------------

def prompt_chartqapro(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    qtype = (sample.get("meta", {}) or {}).get("question_type", "") or ""
    return build_chartqapro_prompt_template(qtype=qtype, question=q)  # noqa: F405

def prompt_embspatial(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    options = sample.get("meta", {}).get("answer_options", [])
    return build_embspatial_prompt_template(question=q, options=options)  # noqa: F405

def prompt_emma(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    options = sample.get("meta", {}).get("options", [])
    return build_emma_prompt_template(question=q, options=options)  # noqa: F405

def prompt_erqa(sample: Dict[str, Any]) -> str:
    return sample.get("question", "") or ""

def prompt_mathvista(sample: Dict[str, Any]) -> str:
    return sample.get("question", "") or ""

def prompt_realunify(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    option = sample.get("meta", {}).get("option", [])
    return build_realunify_prompt_template(question=q, option=option)  # noqa: F405

def prompt_robospatial(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return build_robospatial_prompt_template(question=q)  # noqa: F405

def prompt_rover(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return build_rover_prompt_template(question=q)  # noqa: F405

def prompt_sat(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    options = sample.get("meta", {}).get("options", [])
    options = random.sample(options, len(options)) if options else options
    return build_sat_prompt_template(question=q, options=options)  # noqa: F405

def prompt_visualogic(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return build_visualogic_prompt_template(question=q)  # noqa: F405

def prompt_visualpuzzles(sample: Dict[str, Any]) -> str:
    q = sample.get("question", "") or ""
    return build_visualpuzzles_prompt_template(question=q)  # noqa: F405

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


# -------------------------
# VLM chat helpers
# -------------------------

def build_qwen_chat_prompt(processor, images: List[Image.Image], text: str) -> str:
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def build_glm_chat_prompt(processor, images: List[Image.Image], text: str) -> str:
    messages = [{"role": "user", "content": [*[{"type": "image", "image": im} for im in images], {"type": "text", "text": text}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def decode_generated_only(processor, output_ids, inputs):
    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = output_ids[:, prompt_len:]
    return processor.batch_decode(gen_ids, skip_special_tokens=True)


# -------------------------
# Planner parsing
# -------------------------

def parse_hint(text: str) -> str:
    if text is None:
        return ""
    t = text.strip()
    if not t:
        return ""
    if (t.startswith("{") and t.endswith("}")) or (t.startswith("```") and "{" in t):
        tt = re.sub(r"^```(json)?", "", t.strip(), flags=re.IGNORECASE).strip()
        tt = re.sub(r"```$", "", tt.strip()).strip()
        try:
            obj = json.loads(tt)
            hint = (obj.get("hint", "") or "").strip()
            need = obj.get("need_image", None)
            if need is False:
                return ""
            return hint[:400]
        except Exception:
            pass

    m = re.match(r"^(YES|NO)\s*:\s*(.*)$", t, flags=re.IGNORECASE | re.DOTALL)
    if m:
        if m.group(1).lower() == "no":
            return ""
        return (m.group(2) or "").strip()[:400]

    if t.lower() in {"none", "no", "n/a", "empty", "null"}:
        return ""
    t = re.sub(r"\s+", " ", t).strip()
    return t[:400]


# -------------------------
# Nano-Banana tool: concurrency + rate limit + thread-local client
# -------------------------

class TokenBucketRateLimiter:
    def __init__(self, rate_per_sec: float, burst: int):
        self.rate = float(rate_per_sec)
        self.capacity = int(max(1, burst))
        self.tokens = float(self.capacity)
        self.updated = time.time()
        self.lock = threading.Lock()

    def acquire(self):
        if self.rate <= 0:
            return
        while True:
            with self.lock:
                now = time.time()
                dt = now - self.updated
                self.updated = now
                self.tokens = min(self.capacity, self.tokens + dt * self.rate)
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
            time.sleep(0.01)

class NanoNoImage(Exception):
    """Soft condition: tool returned no image (text-only)."""
    pass

_thread_local = threading.local()

def _get_genai_client(api_key: Optional[str]):
    """
    Create one client per worker thread (fast + avoids unknown global thread-safety).
    """
    client = getattr(_thread_local, "client", None)
    if client is None:
        client = genai.Client(api_key=api_key) if api_key else genai.Client()
        _thread_local.client = client
    return client

def _extract_image_pil_from_response(response) -> Optional[Image.Image]:
    """
    Try hard to find the first inline image in the response and return it as PIL.
    Returns None if not found.
    """
    def iter_parts(resp):
        parts = getattr(resp, "parts", None)
        if parts:
            for p in parts:
                yield p
        for cand in (getattr(resp, "candidates", None) or []):
            content = getattr(cand, "content", None)
            for p in (getattr(content, "parts", None) or []):
                yield p

    for part in iter_parts(response):
        inline = getattr(part, "inline_data", None)
        if inline is not None:
            data = getattr(inline, "data", None)
            if isinstance(data, (bytes, bytearray)):
                return Image.open(io.BytesIO(bytes(data))).convert("RGB")
            try:
                data = inline.get("data", None)
                if isinstance(data, (bytes, bytearray)):
                    return Image.open(io.BytesIO(bytes(data))).convert("RGB")
            except Exception:
                pass

        # fallback: some SDKs let you .as_image(), but it may not be PIL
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

def nano_banana_generate_image(
    model: str,
    hint: str,
    images: List[Image.Image],
    api_key: Optional[str] = None,
) -> Image.Image:
    """
    Multi-image Nano-banana:
      contents=[hint, img1, img2, ...]
    """
    client = _get_genai_client(api_key)

    # Gemini expects a "contents" list mixing text + PIL images
    contents = [hint] + images

    response = client.models.generate_content(
        model=model,
        contents=contents,
    )

    pil = _extract_image_pil_from_response(response)
    if pil is not None:
        return pil

    # collect a bit of text for debugging, but treat as soft skip
    text_bits = []
    parts = getattr(response, "parts", None)
    if parts:
        for part in parts:
            if getattr(part, "text", None):
                text_bits.append(part.text)

    raise NanoNoImage(f"no image returned; text={text_bits[:2]}")

def generate_helpers_via_nano_banana(
    jobs: List[Dict[str, Any]],
    out_img_dir: str,
    model_name: str,
    api_key: Optional[str],
    concurrency: int,
    qps: float,
    retries: int,
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    limiter = TokenBucketRateLimiter(rate_per_sec=qps, burst=max(1, concurrency))
    results: Dict[Tuple[str, int], Dict[str, Any]] = {}

    def _one(job):
        uid = job["uid"]
        sidx = int(job["sample_idx"])
        key = (uid, sidx)

        limiter.acquire()

        last_err = None
        for attempt in range(max(1, retries)):
            try:
                im = nano_banana_generate_image(
                    model=model_name,
                    hint=job["hint"],
                    images=job["images_pil"],   # LIST of PIL images
                    api_key=api_key,
                )
                out_name = f"{uid}__s{sidx:02d}.png"
                out_path = os.path.join(out_img_dir, out_name)
                im.save(out_path)
                return key, {"path": out_path, "pil": im, "error": None}

            except NanoNoImage:
                # Soft skip: final turn will run without helper image
                return key, {"path": None, "pil": None, "error": "nano_no_image"}

            except Exception as e:
                last_err = repr(e)
                time.sleep(min(8.0, (2 ** attempt) + random.random() * 0.25))

        return key, {"path": None, "pil": None, "error": f"nano_banana_failed: {last_err}"}

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = [ex.submit(_one, j) for j in jobs]
        for fut in as_completed(futs):
            k, v = fut.result()
            results[k] = v
    return results


# -------------------------
# Records
# -------------------------

@dataclass
class OutRecord:
    uid: str
    sample_idx: int
    benchmark: str
    split: str

    need_image: bool
    gen_hint: str

    eval_prompt: str
    pred: str
    answer: Optional[str]

    # NOTE: store all originals, not just first
    source_images: List[str]
    output_image: Optional[str]

    meta: Dict[str, Any]
    error: Optional[str]
    raw_planner_text: Optional[str]
    raw_model_text: Optional[str]


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()

    # VLM
    ap.add_argument("--vlm", required=True)
    ap.add_argument("--chat_format", type=str, default="qwen", choices=["qwen", "glm"])
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--max_tokens_plan", type=int, default=128)
    ap.add_argument("--max_tokens_final", type=int, default=256)

    # Data
    ap.add_argument("--input_jsonl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_images", type=int, default=8, help="how many source_images to load for VLM+tool (set large to use all)")

    # Nano-banana
    ap.add_argument("--nano_model", type=str, default="gemini-2.5-flash-image")
    ap.add_argument("--nano_api_key", type=str, default="", help="If empty, relies on env (e.g., GOOGLE_API_KEY)")
    ap.add_argument("--nano_concurrency", type=int, default=2, help="per-rank concurrent API calls")
    ap.add_argument("--nano_qps", type=float, default=0.5, help="per-rank QPS limit; 0 => unlimited (not recommended)")
    ap.add_argument("--nano_retries", type=int, default=2)

    # Control
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--seed_base", type=int, default=1234)
    ap.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16"])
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

    all_samples = load_jsonl(args.input_jsonl)
    shard = shard_contiguous(all_samples, world=world, rank=rank)
    print(f"[rank{rank}] total={len(all_samples)} shard={len(shard)} world={world}")

    # VLM
    processor = AutoProcessor.from_pretrained(args.vlm, trust_remote_code=True, padding_side="left")
    vlm_dtype = torch.bfloat16 if (torch.cuda.is_available() and args.dtype == "bf16") else torch.float16
    vlm = AutoModelForVision2Seq.from_pretrained(
        args.vlm,
        trust_remote_code=True,
        torch_dtype=vlm_dtype,
    ).to(device)
    vlm.eval()

    def build_chat(images: List[Image.Image], text: str) -> str:
        if args.chat_format == "glm":
            return build_glm_chat_prompt(processor, images, text)
        return build_qwen_chat_prompt(processor, images, text)

    # Prompts
    planner_instruction = (
        "You will be given a question and one or more input images. Do NOT answer the question yet. You can call an external tool to generate a helper image.\n"
        "Write a SHORT instruction for generating ONE helper image that will help answer the question.\n"
        "The helper image may be an annotated version, a zoomed view, a simplified diagram/table, or a redraw or anything else that you think may help.\n"
        "Return ONLY the instruction text.\n\n"
    )

    helper_policy = (
        "You will see (A) the ORIGINAL input image(s) and (B) an OPTIONAL GENERATED helper image.\n"
        "Answer using evidence from all provided image(s).\n"
    )

    pbar = tqdm(
        total=len(shard),
        desc=f"[rank{rank}] interleave2turn+nano",
        disable=not accelerator.is_local_main_process,
        dynamic_ncols=True,
    )

    n_written, n_skipped = 0, 0
    buf: List[Dict[str, Any]] = []

    def _load_images(paths: List[str]) -> Tuple[List[Image.Image], List[str], Optional[str]]:
        used = []
        imgs = []
        for p in paths:
            if not p or not os.path.exists(str(p)):
                continue
            try:
                imgs.append(to_pil(str(p)))
                used.append(str(p))
            except Exception:
                continue
            if len(imgs) >= max(1, args.max_images):
                break
        if not imgs:
            return [], [], "missing_source_images"
        return imgs, used, None

    def flush_batch(batch: List[Dict[str, Any]], f):
        nonlocal n_written, n_skipped

        expanded: List[Tuple[Dict[str, Any], int]] = []
        for s in batch:
            uid0 = safe_uid(s.get("uid", ""))
            for sidx in range(args.num_samples):
                if args.resume and ((uid0, sidx) in done_pairs):
                    n_skipped += 1
                    continue
                expanded.append((s, sidx))
        if not expanded:
            return

        # ---- Turn 1: planner (batched) ----
        plan_prompts: List[str] = []
        plan_images_batch: List[List[Image.Image]] = []
        plan_items: List[Tuple[Dict[str, Any], int]] = []
        all_pils: List[List[Image.Image]] = []
        all_paths: List[List[str]] = []

        for s, sidx in expanded:
            uid = safe_uid(s.get("uid", ""))
            img_paths = list(s.get("source_images", []) or [])
            pil_imgs, used_paths, err = _load_images(img_paths)

            if err is not None:
                rec = OutRecord(
                    uid=uid,
                    sample_idx=int(sidx),
                    benchmark=str(s.get("benchmark", "")),
                    split=str(s.get("split", "")),
                    need_image=False,
                    gen_hint="",
                    eval_prompt=build_eval_prompt(s),
                    pred="",
                    answer=s.get("answer", None),
                    source_images=img_paths[: max(1, args.max_images)],
                    output_image=None,
                    meta=s.get("meta", {}) or {},
                    error=err,
                    raw_planner_text=None,
                    raw_model_text=None,
                )
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
                n_written += 1
                continue

            qtext = build_eval_prompt(s)
            plan_text = planner_instruction + qtext
            chat = build_chat(pil_imgs, plan_text)

            plan_prompts.append(chat)
            plan_images_batch.append(pil_imgs)
            plan_items.append((s, sidx))
            all_pils.append(pil_imgs)
            all_paths.append(used_paths)

        if not plan_items:
            return

        plan_inputs = processor(text=plan_prompts, images=plan_images_batch, return_tensors="pt", padding=True)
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
            for (s, sidx), used_paths in zip(plan_items, all_paths):
                uid = safe_uid(s.get("uid", ""))
                rec = OutRecord(
                    uid=uid,
                    sample_idx=int(sidx),
                    benchmark=str(s.get("benchmark", "")),
                    split=str(s.get("split", "")),
                    need_image=False,
                    gen_hint="",
                    eval_prompt=build_eval_prompt(s),
                    pred="",
                    answer=s.get("answer", None),
                    source_images=used_paths,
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

        # ---- Tool: Nano-banana (concurrent) ----
        helper_imgs: List[Optional[Image.Image]] = [None] * len(plan_items)
        helper_paths: List[Optional[str]] = [None] * len(plan_items)
        tool_errs: List[Optional[str]] = [None] * len(plan_items)

        gen_idx = [i for i, h in enumerate(hints) if h]
        if gen_idx:
            jobs = []
            for i in gen_idx:
                s, sidx = plan_items[i]
                uid = safe_uid(s.get("uid", ""))
                seed = args.seed_base + stable_int_seed(f"{uid}::s{sidx}")
                jobs.append({
                    "uid": uid,
                    "sample_idx": int(sidx),
                    "images_pil": all_pils[i],
                    "hint": hints[i],
                    "seed": int(seed),
                })

            api_res = generate_helpers_via_nano_banana(
                jobs=jobs,
                out_img_dir=img_dir,
                model_name=args.nano_model,
                api_key=args.nano_api_key if args.nano_api_key else None,
                concurrency=args.nano_concurrency,
                qps=args.nano_qps,
                retries=args.nano_retries,
            )

            for i in gen_idx:
                s, sidx = plan_items[i]
                uid = safe_uid(s.get("uid", ""))
                r = api_res.get((uid, int(sidx)), None)
                if r is None:
                    tool_errs[i] = "nano_missing_result"
                    continue
                tool_errs[i] = r["error"]
                helper_paths[i] = r["path"]
                helper_imgs[i] = r["pil"]

        # ---- Turn 2: final inference ----
        final_outputs: List[str] = [""] * len(plan_items)
        final_raw: List[Optional[str]] = [None] * len(plan_items)
        final_errs: List[Optional[str]] = [None] * len(plan_items)

        def run_final(sub_indices: List[int], use_helper: bool):
            if not sub_indices:
                return
            prompts = []
            images_batch = []
            sub_map = []

            for i in sub_indices:
                s, sidx = plan_items[i]
                qtext = build_eval_prompt(s)

                if use_helper and helper_imgs[i] is not None:
                    imgs = all_pils[i] + [helper_imgs[i]]
                    text = qtext + "\n\n" + helper_policy + "\nReturn only the final answer."
                else:
                    imgs = all_pils[i]
                    text = qtext + "\n\nReturn only the final answer."

                chat = build_chat(imgs, text)
                prompts.append(chat)
                images_batch.append(imgs)
                sub_map.append(i)

            fin_inputs = processor(text=prompts, images=images_batch, return_tensors="pt", padding=True)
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

        # ---- Write records ----
        for i, ((s, sidx), raw_plan) in enumerate(zip(plan_items, plan_decoded)):
            uid = safe_uid(s.get("uid", ""))
            hint = hints[i]
            need_image = bool(hint)

            err = None
            # Treat nano_no_image as NOT an error (soft skip)
            if tool_errs[i] and tool_errs[i] != "nano_no_image":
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
                source_images=all_paths[i],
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
            if accelerator.is_local_main_process and (len(buf) <= 1):
                pbar.set_postfix(wrote=n_written, skipped=n_skipped, buf=len(buf))

        if buf:
            flush_batch(buf, f)
            f.flush()

    if accelerator.is_local_main_process:
        pbar.close()

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        merged = merge_rank_outputs(args.out_dir, final_name="outputs.all.jsonl", delete_shards=args.delete_shards)
        print(f"[done] world={world} merged={merged}")
        print(f"[done] images_dir={os.path.join(args.out_dir, 'images')}")

    print(f"[rank{rank}] wrote={n_written} skipped={n_skipped} out={out_path}")


if __name__ == "__main__":
    main()
