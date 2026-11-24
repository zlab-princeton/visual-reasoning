#!/usr/bin/env python3
"""
FLUX.1 Kontext dev Img2Img batched inference (torchrun multi-GPU) driven by Stage-1 planner JSONL.

Stage-1 expected fields (same as your SD3.5 script):
- uid: str
- gen_hint: str                        # main prompt (may be empty if stage1 failed)
- gen_hint_json: dict (optional)       # {"hint", "constraints", "avoid", "why"} or legacy
- source_images: List[str]             # required (init image path)
- meta: dict (optional)
- error: str (optional)

This script:
- By default: generates only when gen_hint is non-empty.
- If --always_generate: always generates; if gen_hint empty, builds a fallback prompt.
- Uses source_images[src_image_index] as init image.
- Each rank writes: out_dir/outputs.rank{rank}.jsonl
- Rank0 merges to: out_dir/outputs.all.jsonl (optional deletes shards)
- Saves generated images under: out_dir/images/
"""

import argparse
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from diffusers import FluxKontextPipeline
from PIL import Image
from tqdm.auto import tqdm


# -------------------------
# Dist utils (torchrun)
# -------------------------
def get_dist_info() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return rank, world, local_rank


def shard_stride(items: list[Any], world: int, rank: int) -> list[Any]:
    return [items[i] for i in range(rank, len(items), world)]


def iter_batches(items: list[Any], bs: int):
    for i in range(0, len(items), bs):
        yield items[i : i + bs]


# -------------------------
# Path/model resolver
# -------------------------
def looks_like_diffusers_dir(p: str) -> bool:
    if not os.path.isdir(p):
        return False
    if os.path.isfile(os.path.join(p, "model_index.json")):
        return True
    if os.path.isfile(os.path.join(p, "config.json")):
        return True
    return False


def resolve_model_path(model_arg: str, ckpt_root: str | None) -> str:
    if os.path.isdir(model_arg):
        if not looks_like_diffusers_dir(model_arg):
            raise FileNotFoundError(f"--model={model_arg} exists but doesn't look like a diffusers model dir.")
        return os.path.abspath(model_arg)

    if ckpt_root:
        ckpt_root = os.path.abspath(ckpt_root)
        cand = os.path.join(ckpt_root, model_arg)
        if os.path.isdir(cand) and looks_like_diffusers_dir(cand):
            return os.path.abspath(cand)

        for sub in sorted(os.listdir(ckpt_root)):
            subdir = os.path.join(ckpt_root, sub)
            if not os.path.isdir(subdir):
                continue
            cand2 = os.path.join(subdir, model_arg)
            if os.path.isdir(cand2) and looks_like_diffusers_dir(cand2):
                return os.path.abspath(cand2)

    return model_arg  # HF id


# -------------------------
# JSONL parsing
# -------------------------
def safe_id(s: str) -> str:
    s = str(s)
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s)
    return s[:200]


def stable_int_seed(key: str, mod: int = 2**31 - 1) -> int:
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(h[:8], 16) % mod


def pick_source_image(obj: dict[str, Any], src_images_key: str, index: int) -> str | None:
    v = obj.get(src_images_key)
    if isinstance(v, list) and len(v) > index and isinstance(v[index], str):
        return v[index]
    if isinstance(v, str):
        return v
    return None


def _as_list_str(x) -> list[str]:
    if x is None:
        return []
    if isinstance(x, list):
        return [str(v) for v in x if v is not None]
    return [str(x)]


def build_fallback_prompt(obj: dict[str, Any]) -> str:
    q = (obj.get("question", "") or "").strip()
    gj = obj.get("gen_hint_json")

    constraints = []
    avoid = []
    why = ""
    if isinstance(gj, dict):
        constraints = _as_list_str(gj.get("constraints", []))
        avoid = _as_list_str(gj.get("avoid", []))
        why = str(gj.get("why", "") or "")

    parts = []
    if q:
        parts.append(f"Create a minimal helper image to support answering: {q}")
    if why:
        parts.append(f"Goal: {why}")
    if constraints:
        parts.append("Constraints: " + "; ".join(constraints[:6]))
    if avoid:
        parts.append("Avoid: " + "; ".join(avoid[:6]))

    prompt = " ".join(parts).strip()
    return prompt[:800] if prompt else "Create a minimal, clear helper diagram relevant to the question."


def load_and_flatten_planner_jsonl(
    input_jsonl: str,
    id_key: str,
    hint_key: str,
    src_images_key: str,
    src_image_index: int,
    seed_base: int,
    seed_mode: str,
    seed_stride: int,
    num_samples: int,
    default_negative_prompt: str,
    always_generate: bool,
    skip_if_empty: bool,
) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    with open(input_jsonl, encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            uid = safe_id(obj.get(id_key, f"{line_idx:08d}"))

            prompt = (obj.get(hint_key, "") or "").strip()
            src_img = pick_source_image(obj, src_images_key, src_image_index)

            meta = {
                "planner_line_idx": line_idx,
                "planner_error": obj.get("error", None),
                "planner_meta": obj.get("meta", {}),
                "gen_hint_json": obj.get("gen_hint_json", None),
                "benchmark": obj.get("benchmark", None),
                "split": obj.get("split", None),
            }

            if always_generate and (not prompt):
                prompt = build_fallback_prompt(obj)

            if (not prompt) and skip_if_empty:
                flat.append({
                    "uid": uid,
                    "prompt": "",
                    "negative_prompt": obj.get("negative_prompt", default_negative_prompt),
                    "source_image": src_img,
                    "seed": seed_base,
                    "sample_idx": 0,
                    "meta": meta,
                    "_skip_reason": "empty gen_hint",
                })
                continue

            for sidx in range(num_samples):
                if seed_mode == "fixed":
                    seed = seed_base + sidx * seed_stride
                else:
                    base_seed = seed_base + stable_int_seed(f"{uid}::base")
                    seed = base_seed + stable_int_seed(f"{uid}::s{sidx}")
                flat.append({
                    "uid": uid,
                    "prompt": str(prompt),
                    "negative_prompt": obj.get("negative_prompt", default_negative_prompt),
                    "source_image": src_img,
                    "seed": int(seed),
                    "sample_idx": int(sidx),
                    "meta": meta,
                })

    return flat


# -------------------------
# Image utils
# -------------------------
def load_image_local(path: str, size: int | None) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if size is not None:
        img = img.resize((size, size), Image.LANCZOS)
    return img


# -------------------------
# Output record
# -------------------------
@dataclass
class FluxRecord:
    uid: str
    need_image: bool
    prompt: str
    negative_prompt: str
    seed: int
    sample_idx: int
    source_image: str | None
    output_image: str | None
    error: str | None
    meta: dict[str, Any]


def merge_rank_outputs(out_dir: Path, world: int, final_name: str, delete_shards: bool) -> str:
    merged = out_dir / final_name
    tmp = out_dir / (final_name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fout:
        for r in range(world):
            part = out_dir / f"outputs.rank{r}.jsonl"
            if not part.exists():
                continue
            with open(part, encoding="utf-8") as fin:
                for line in fin:
                    fout.write(line)
    os.replace(tmp, merged)

    if delete_shards:
        for r in range(world):
            part = out_dir / f"outputs.rank{r}.jsonl"
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass

    return str(merged)


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model", required=True, help="HF id OR local path OR folder name under --ckpt_root")
    ap.add_argument("--ckpt_root", default="", help="Optional root containing many model folders")

    ap.add_argument("--input_jsonl", required=True, help="Stage1 outputs.all.jsonl")
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--id_key", default="uid")
    ap.add_argument("--hint_key", default="gen_hint")
    ap.add_argument("--src_images_key", default="source_images")
    ap.add_argument("--src_image_index", type=int, default=0)

    ap.add_argument("--skip_if_empty", action="store_true")
    ap.add_argument("--always_generate", action="store_true")

    # Flux Kontext sizing:
    # Passing height/width helps avoid default 1024 crop behavior in some versions.
    ap.add_argument("--size", type=int, default=1024, help="Square resize; 0 keeps original image size")
    ap.add_argument("--batch_size", type=int, default=2)

    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--true_cfg_scale", type=float, default=1.0, help="FluxKontextPipeline true_cfg_scale")
    ap.add_argument("--negative_prompt", type=str, default="")

    ap.add_argument("--seed_base", type=int, default=1234)
    ap.add_argument(
        "--seed_mode",
        choices=["uid", "fixed"],
        default="uid",
        help="uid: deterministic per-item seeds; fixed: seed_base + sample_idx * seed_stride",
    )
    ap.add_argument("--seed_stride", type=int, default=1000)
    ap.add_argument("--num_samples", type=int, default=1)

    ap.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--resume", action="store_true")

    ap.add_argument("--final_name", default="outputs.all.jsonl")
    ap.add_argument("--delete_shards", action="store_true")

    args = ap.parse_args()

    rank, world, local_rank = get_dist_info()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group(backend="nccl")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    size = None if args.size == 0 else args.size

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    model_path = resolve_model_path(args.model, args.ckpt_root if args.ckpt_root else None)
    if rank == 0:
        print(f"[model] {args.model} -> {model_path}")

    items = load_and_flatten_planner_jsonl(
        input_jsonl=args.input_jsonl,
        id_key=args.id_key,
        hint_key=args.hint_key,
        src_images_key=args.src_images_key,
        src_image_index=args.src_image_index,
        seed_base=args.seed_base,
        seed_mode=args.seed_mode,
        seed_stride=args.seed_stride,
        num_samples=args.num_samples,
        default_negative_prompt=args.negative_prompt,
        always_generate=args.always_generate,
        skip_if_empty=args.skip_if_empty and (not args.always_generate),
    )
    my_items = shard_stride(items, world, rank)

    pipe = FluxKontextPipeline.from_pretrained(model_path, torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)

    # optional compile (best-effort)
    if args.compile and hasattr(pipe, "transformer"):
        pipe.transformer = torch.compile(pipe.transformer, mode="max-autotune", fullgraph=False)

    rank_jsonl = out_dir / f"outputs.rank{rank}.jsonl"
    f_out = open(rank_jsonl, "w", encoding="utf-8")

    pbar = tqdm(
        total=len(my_items),
        desc=f"[rank{rank}] flux kontext img2img",
        disable=(local_rank != 0),
        dynamic_ncols=True,
    )

    # warmup (best-effort)
    if len(my_items) > 0:
        w = my_items[0]
        if w.get("source_image") and w.get("prompt"):
            try:
                w_img = load_image_local(w["source_image"], size)
                w_gen = torch.Generator(device=str(device)).manual_seed(int(w["seed"]))
                h, w_ = w_img.size[1], w_img.size[0]
                _ = pipe(
                    image=w_img,
                    prompt=w["prompt"],
                    negative_prompt=w.get("negative_prompt", ""),
                    guidance_scale=float(args.guidance),
                    true_cfg_scale=float(args.true_cfg_scale),
                    num_inference_steps=int(args.steps),
                    height=int(h),
                    width=int(w_),
                    generator=w_gen,
                )
            except Exception:
                pass

    for batch in iter_batches(my_items, args.batch_size):
        run_batch(batch, args, pipe, size, img_dir, f_out, device)
        pbar.update(len(batch))

    f_out.close()
    pbar.close()

    if world > 1:
        dist.barrier()
    if rank == 0:
        merged = merge_rank_outputs(out_dir, world, final_name=args.final_name, delete_shards=args.delete_shards)
        print(f"[rank0] merged: {merged}")
        print(f"[rank0] images dir: {img_dir.resolve()}")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def run_batch(
    batch: list[dict[str, Any]],
    args,
    pipe: FluxKontextPipeline,
    size: int | None,
    img_dir: Path,
    f_out,
    device: torch.device,
):
    prompts, negs, init_images, gens = [], [], [], []
    save_paths: list[Path] = []
    rec_items: list[dict[str, Any]] = []

    # For Flux Kontext, height/width are per-image; we’ll pass per-batch only if consistent.
    heights: list[int] = []
    widths: list[int] = []

    for it in batch:
        uid = it["uid"]
        prompt = (it.get("prompt", "") or "").strip()
        seed = int(it["seed"])
        sidx = int(it.get("sample_idx", 0))

        if (not prompt) and (args.skip_if_empty and (not args.always_generate)):
            rec = FluxRecord(
                uid=uid,
                need_image=False,
                prompt="",
                negative_prompt=str(it.get("negative_prompt", "")),
                seed=seed,
                sample_idx=sidx,
                source_image=it.get("source_image", None),
                output_image=None,
                error=it.get("_skip_reason", "empty gen_hint"),
                meta=dict(it.get("meta", {})),
            )
            f_out.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            continue

        if (not prompt) or (not it.get("source_image")):
            rec = FluxRecord(
                uid=uid,
                need_image=False,
                prompt=str(it.get("prompt", "")),
                negative_prompt=str(it.get("negative_prompt", "")),
                seed=seed,
                sample_idx=sidx,
                source_image=it.get("source_image", None),
                output_image=None,
                error="missing prompt or source_image",
                meta=dict(it.get("meta", {})),
            )
            f_out.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            continue

        out_name = f"{uid}__s{sidx:02d}.png"
        out_path = img_dir / out_name

        if args.resume and out_path.exists():
            rec = FluxRecord(
                uid=uid,
                need_image=True,
                prompt=str(it["prompt"]),
                negative_prompt=str(it["negative_prompt"]),
                seed=seed,
                sample_idx=sidx,
                source_image=str(it["source_image"]),
                output_image=str(out_path),
                error=None,
                meta={**dict(it.get("meta", {})), "resumed": True, "sample_idx": sidx},
            )
            f_out.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            continue

        img = load_image_local(str(it["source_image"]), size)
        w, h = img.size

        prompts.append(str(it["prompt"]))
        negs.append(str(it.get("negative_prompt", "")))
        init_images.append(img)
        gens.append(torch.Generator(device=str(device)).manual_seed(seed))

        widths.append(int(w))
        heights.append(int(h))

        save_paths.append(out_path)
        rec_items.append(it)

    if len(prompts) == 0:
        return

    # If images are different sizes, Flux Kontext batching may break; fall back to per-item.
    same_size = (len(set(widths)) == 1) and (len(set(heights)) == 1)

    def write_fail_all(err: Exception):
        for it, out_path in zip(rec_items, save_paths):
            rec = FluxRecord(
                uid=it["uid"],
                need_image=True,
                prompt=str(it["prompt"]),
                negative_prompt=str(it.get("negative_prompt", "")),
                seed=int(it["seed"]),
                sample_idx=int(it.get("sample_idx", 0)),
                source_image=str(it["source_image"]),
                output_image=str(out_path),
                error=f"pipe failed: {repr(err)}",
                meta=dict(it.get("meta", {})),
            )
            f_out.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

    try:
        if same_size:
            empty = [""] * len(prompts)
            result = pipe(
                image=init_images,
                prompt=empty,
                negative_prompt=empty,
                prompt_2=prompts,
                negative_prompt_2=negs,
                guidance_scale=float(args.guidance),
                true_cfg_scale=float(args.true_cfg_scale),
                num_inference_steps=int(args.steps),
                height=int(heights[0]),
                width=int(widths[0]),
                generator=gens,
            )
            images = result.images
        else:
            # safer: one-by-one if mixed sizes in the batch
            images = []

            for img, p, n, g, h, w in zip(init_images, prompts, negs, gens, heights, widths):
                out = pipe(
                    image=img,
                    prompt="",
                    negative_prompt="",
                    prompt_2=p,
                    negative_prompt_2=n,
                    guidance_scale=float(args.guidance),
                    true_cfg_scale=float(args.true_cfg_scale),
                    num_inference_steps=int(args.steps),
                    height=int(h),
                    width=int(w),
                    generator=g,
                )
                images.append(out.images[0])

    except Exception as e:
        write_fail_all(e)
        return

    for img, it, out_path in zip(images, rec_items, save_paths):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)

        rec = FluxRecord(
            uid=it["uid"],
            need_image=True,
            prompt=str(it["prompt"]),
            negative_prompt=str(it.get("negative_prompt", "")),
            seed=int(it["seed"]),
            sample_idx=int(it.get("sample_idx", 0)),
            source_image=str(it["source_image"]),
            output_image=str(out_path),
            error=None,
            meta=dict(it.get("meta", {})),
        )
        f_out.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
