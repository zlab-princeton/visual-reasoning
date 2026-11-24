#!/usr/bin/env python3
"""Local multi-GPU final-answer ablation with fixed plans and visual seeds.

The script joins Stage-1 planner records with Stage-2 FLUX records and runs
Qwen3-VL under five conditions:

  base                  original image(s), question
  text                  original image(s), question, fixed generation hint
  text_duplicate_image  text condition plus a duplicate of the first original
  visual                original image(s), question, generated helper image
  text_visual           text condition plus the generated helper image

Static conditions run once per UID. Visual conditions run once per Stage-2
sample/seed. Final decoding is deterministic by default so variation across
visual samples is attributable to the generated input.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from PIL import Image
from tqdm.auto import tqdm

try:
    from transformers import AutoModelForVision2Seq as AutoVLM
except ImportError:  # transformers >= 5
    from transformers import AutoModelForImageTextToText as AutoVLM
from transformers import AutoProcessor

STATIC_CONDITIONS = (
    "base",
    "text",
    "text_duplicate_image",
)
VISUAL_CONDITIONS = ("visual", "text_visual")
ALL_CONDITIONS = STATIC_CONDITIONS + VISUAL_CONDITIONS

FINAL_INSTRUCTION = "\n\nReturn only the final answer. Do not explain."
TEXT_TEMPLATE = (
    "\n\nA planning hint was produced before answering. Use it as a reasoning "
    "instruction; it is not the answer:\n<hint>{hint}</hint>"
)
VISUAL_NOTE = (
    "\n\nThe last image is a generated helper image intended to assist with "
    "the question. Use it together with the original image(s)."
)


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def safe_uid(value: Any) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value))[:200]


def shard_contiguous(items: Sequence[Any], world: int, rank: int) -> Sequence[Any]:
    per = (len(items) + world - 1) // world
    start = rank * per
    return items[start : min(len(items), start + per)]


def batches(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def to_pil(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value)).convert("RGB")
    if isinstance(value, str):
        return Image.open(value).convert("RGB")
    if isinstance(value, dict):
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
    raise TypeError(f"Unsupported image value: {type(value)}")


def maybe_resize(image: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0 or max(image.size) <= max_side:
        return image
    scale = max_side / float(max(image.size))
    size = tuple(max(1, int(round(v * scale))) for v in image.size)
    return image.resize(size, Image.BICUBIC)


def sample_idx_from_stage2(row: dict[str, Any]) -> int:
    """Support old Stage-2 files that forgot sample_idx at the top level."""
    if row.get("sample_idx") is not None:
        return int(row["sample_idx"])
    meta = row.get("meta") or {}
    if meta.get("sample_idx") is not None:
        return int(meta["sample_idx"])
    output_image = str(row.get("output_image") or "")
    match = re.search(r"__s(\d+)\.[^.]+$", output_image)
    return int(match.group(1)) if match else 0


def stage2_index(rows: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped_by_sample: dict[str, dict[int, dict[str, Any]]] = {}
    for row in rows:
        uid = safe_uid(row.get("uid", ""))
        normalized = dict(row)
        normalized["sample_idx"] = sample_idx_from_stage2(row)
        sample_idx = int(normalized["sample_idx"])
        existing = grouped_by_sample.setdefault(uid, {}).get(sample_idx)
        existing_ok = bool(existing and not existing.get("error") and existing.get("output_image"))
        current_ok = bool(not normalized.get("error") and normalized.get("output_image"))
        if existing is None or (current_ok and not existing_ok):
            grouped_by_sample[uid][sample_idx] = normalized
    return {
        uid: [by_sample[idx] for idx in sorted(by_sample)]
        for uid, by_sample in grouped_by_sample.items()
    }


@dataclass
class WorkItem:
    uid: str
    condition: str
    sample_idx: int
    visual_seed: int | None
    planner: dict[str, Any]
    stage2: dict[str, Any] | None
    hint: str


def make_work_items(
    planners: Sequence[dict[str, Any]],
    generated: dict[str, list[dict[str, Any]]],
    conditions: Sequence[str],
    num_visual_samples: int,
) -> list[WorkItem]:
    items: list[WorkItem] = []
    for planner in planners:
        uid = str(planner.get("uid", ""))
        uid_safe = safe_uid(uid)
        hint = str(planner.get("gen_hint") or "").strip()

        for condition in conditions:
            if condition in STATIC_CONDITIONS:
                items.append(WorkItem(
                    uid=uid,
                    condition=condition,
                    sample_idx=-1,
                    visual_seed=None,
                    planner=planner,
                    stage2=None,
                    hint=hint,
                ))
                continue

            candidates = generated.get(uid_safe, [])
            if num_visual_samples > 0:
                candidates = candidates[:num_visual_samples]
            for row in candidates:
                items.append(WorkItem(
                    uid=uid,
                    condition=condition,
                    sample_idx=int(row["sample_idx"]),
                    visual_seed=int(row["seed"]) if row.get("seed") is not None else None,
                    planner=planner,
                    stage2=row,
                    hint=hint,
                ))
    return items


def item_key(uid: str, condition: str, sample_idx: int) -> tuple[str, str, int]:
    return str(uid), str(condition), int(sample_idx)


def load_done_keys(paths: Sequence[Path]) -> set:
    done = set()
    for path in paths:
        if not path.exists():
            continue
        for row in load_jsonl(str(path)):
            if row.get("error") or not str(row.get("pred") or "").strip():
                continue
            done.add(item_key(
                row.get("uid", ""),
                row.get("condition", ""),
                row.get("sample_idx", -1),
            ))
    return done


def merge_rank_outputs(out_dir: Path, world: int) -> Path:
    final_path = out_dir / "outputs.all.jsonl"
    tmp_path = out_dir / "outputs.all.jsonl.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fout:
        for rank in range(world):
            shard = out_dir / f"outputs.rank{rank}.jsonl"
            if shard.exists():
                with open(shard, encoding="utf-8") as fin:
                    shutil.copyfileobj(fin, fout)
    os.replace(tmp_path, final_path)
    return final_path


def build_prompt(eval_prompt: str, condition: str, hint: str) -> str:
    text = eval_prompt.rstrip()
    if condition in {"text", "text_duplicate_image", "text_visual"}:
        text += TEXT_TEMPLATE.format(hint=hint)
    if condition in VISUAL_CONDITIONS:
        text += VISUAL_NOTE
    return text + FINAL_INSTRUCTION


def build_chat(processor, images: Sequence[Image.Image], text: str) -> str:
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": text})
    return processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )


def decode_generated(processor, output_ids: torch.Tensor, input_ids: torch.Tensor) -> list[str]:
    generated = output_ids[:, input_ids.shape[1]:]
    return processor.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def base_record(item: WorkItem) -> dict[str, Any]:
    planner = item.planner
    stage2 = item.stage2 or {}
    return {
        "uid": item.uid,
        "condition": item.condition,
        "sample_idx": item.sample_idx,
        "visual_seed": item.visual_seed,
        "benchmark": planner.get("benchmark", ""),
        "split": planner.get("split", ""),
        "question": planner.get("question", ""),
        "eval_prompt": planner.get("question", ""),
        "answer": planner.get("answer"),
        "source_images": planner.get("source_images", []) or [],
        "gen_hint": str(planner.get("gen_hint") or ""),
        "condition_hint": item.hint,
        "output_image": stage2.get("output_image"),
        "meta": planner.get("meta", {}) or {},
    }


def parse_conditions(raw: str) -> tuple[str, ...]:
    values = tuple(x.strip() for x in raw.split(",") if x.strip())
    unknown = sorted(set(values) - set(ALL_CONDITIONS))
    if unknown:
        raise ValueError(f"Unknown condition(s): {unknown}; choose from {ALL_CONDITIONS}")
    if not values:
        raise ValueError("At least one --conditions value is required")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fixed-plan local Qwen final-answer ablation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--planner_jsonl", required=True)
    parser.add_argument("--generation_jsonl", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--conditions", default=",".join(ALL_CONDITIONS))
    parser.add_argument("--num_visual_samples", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_images", type=int, default=10)
    parser.add_argument("--max_image_side", type=int, default=0)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow_invalid_hints",
        action="store_true",
        help="Keep planner rows with an empty hint or planner error (not recommended).",
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    conditions = parse_conditions(args.conditions)
    accelerator = Accelerator()
    rank = accelerator.process_index
    world = accelerator.num_processes
    device = accelerator.device

    planners = load_jsonl(args.planner_jsonl)
    if args.limit > 0:
        planners = planners[:args.limit]
    if not args.allow_invalid_hints:
        before = len(planners)
        planners = [
            row for row in planners
            if str(row.get("gen_hint") or "").strip() and not row.get("error")
        ]
        if accelerator.is_main_process:
            print(f"[cohort] valid fixed hints={len(planners)} excluded={before - len(planners)}")
    if not planners:
        raise ValueError("No planner rows with valid non-empty hints")
    generated = stage2_index(load_jsonl(args.generation_jsonl))
    all_items = make_work_items(
        planners,
        generated,
        conditions,
        args.num_visual_samples,
    )
    my_items = list(shard_contiguous(all_items, world, rank))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rank_path = out_dir / f"outputs.rank{rank}.jsonl"
    done_paths = [rank_path, out_dir / "outputs.all.jsonl"] if args.resume else []
    done = load_done_keys(done_paths)
    pending = [
        item for item in my_items
        if item_key(item.uid, item.condition, item.sample_idx) not in done
    ]
    print(
        f"[rank{rank}] planners={len(planners)} items={len(all_items)} "
        f"shard={len(my_items)} pending={len(pending)} world={world}"
    )

    if not pending:
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            final_path = merge_rank_outputs(out_dir, world)
            print(f"[done] nothing pending; merged -> {final_path}")
        return

    processor = AutoProcessor.from_pretrained(
        args.model,
        trust_remote_code=True,
        padding_side="left",
    )
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    model = AutoVLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    do_sample = args.temperature > 0
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_tokens,
        "do_sample": do_sample,
        "use_cache": True,
    }
    if do_sample:
        generation_kwargs["temperature"] = args.temperature
        generation_kwargs["top_p"] = args.top_p

    mode = "a" if args.resume else "w"
    progress = tqdm(
        total=len(pending),
        desc=f"[rank{rank}] stage3",
        disable=not accelerator.is_local_main_process,
        dynamic_ncols=True,
    )

    with open(rank_path, mode, encoding="utf-8") as fout:
        for batch in batches(pending, args.batch_size):
            valid: list[tuple[WorkItem, list[Image.Image], str]] = []
            for item in batch:
                record = base_record(item)
                try:
                    paths = list(record["source_images"])[:args.max_images]
                    images = [maybe_resize(to_pil(path), args.max_image_side) for path in paths]
                    if not images:
                        raise ValueError("missing original images")

                    if item.condition == "text_duplicate_image":
                        images.append(images[0].copy())

                    if item.condition in VISUAL_CONDITIONS:
                        helper_path = str(record.get("output_image") or "")
                        if not helper_path or not os.path.exists(helper_path):
                            raise FileNotFoundError(f"missing helper image: {helper_path}")
                        images.append(maybe_resize(to_pil(helper_path), args.max_image_side))

                    prompt = build_prompt(
                        str(record.get("eval_prompt") or ""),
                        item.condition,
                        item.hint,
                    )
                    valid.append((item, images, prompt))
                except Exception as exc:
                    record.update({
                        "pred": "",
                        "raw_model_text": None,
                        "prompt": "",
                        "error": f"prepare_failed: {exc!r}",
                    })
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    progress.update(1)

            if not valid:
                fout.flush()
                continue

            try:
                chats = [build_chat(processor, images, prompt)
                         for _, images, prompt in valid]
                image_batch = [images for _, images, _ in valid]
                inputs = processor(
                    text=chats,
                    images=image_batch,
                    return_tensors="pt",
                    padding=True,
                )
                inputs.pop("token_type_ids", None)
                inputs = {key: value.to(device) for key, value in inputs.items()}
                with torch.inference_mode():
                    output_ids = model.generate(**inputs, **generation_kwargs)
                decoded = decode_generated(processor, output_ids, inputs["input_ids"])

                for (item, _, prompt), raw in zip(valid, decoded):
                    record = base_record(item)
                    record.update({
                        "pred": (raw or "").strip(),
                        "raw_model_text": raw,
                        "prompt": prompt,
                        "error": None,
                    })
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    progress.update(1)
            except Exception as exc:
                for item, _, prompt in valid:
                    record = base_record(item)
                    record.update({
                        "pred": "",
                        "raw_model_text": None,
                        "prompt": prompt,
                        "error": f"generate_failed: {exc!r}",
                    })
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    progress.update(1)
            fout.flush()

    progress.close()
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_path = merge_rank_outputs(out_dir, world)
        print(f"[done] merged -> {final_path}")


if __name__ == "__main__":
    main()
