#!/usr/bin/env python3
"""
ERQA TFRecord -> unified JSONL + dumped images (same schema as your other benchmarks)

Output schema per line (JSONL):
{
  "uid": "...",
  "benchmark": "ERQA",
  "split": "test",
  "question": "...",
  "answer": "...",
  "source_images": [".../images/<uid>__img00.png", ...],
  "meta": {
    "question_type": ["..."],
    "visual_indices": [0, 1, ...],
    "num_images": 3,
    "tfrecord": "erqa.tfrecord",
    "shard_index": 0,
    "num_shards": 8
  }
}

Typical usage (8-way sharded):
  # run 8 separate jobs (SLURM array or manual)
  python src/preprocess_erqa.py \
    --tfrecord data/raw/ERQA/erqa.tfrecord \
    --split test \
    --out_root data/processed \
    --num_shards 8 \
    --shard_index 0

After all shards finish (once):
  python src/preprocess_erqa.py \
    --out_root data/processed \
    --split test \
    --merge_parts \
    --num_shards 8
"""

import argparse
import base64
import glob
import hashlib
import io
import json
import os
import re
import shutil
from typing import Any, Dict, List, Optional

from PIL import Image
from tqdm.auto import tqdm

# TF is required for TFRecord reading/parsing
import tensorflow as tf


# -------------------------
# Utils (match your style)
# -------------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def stable_hash(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def safe_filename(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(s))
    return s[:200]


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
        # lossless preserves text-like details better
        im.save(path, format="WEBP", lossless=True, quality=100, method=6)
    else:
        im.save(path, format="PNG")


# -------------------------
# ERQA TFRecord parse
# -------------------------
def _erqa_parse_example(example_proto):
    feature_description = {
        "answer": tf.io.FixedLenFeature([], tf.string),
        "image/encoded": tf.io.VarLenFeature(tf.string),   # multiple images
        "question_type": tf.io.VarLenFeature(tf.string),   # list (often length 1)
        "visual_indices": tf.io.VarLenFeature(tf.int64),   # list
        "question": tf.io.FixedLenFeature([], tf.string),
    }
    ex = tf.io.parse_single_example(example_proto, feature_description)
    ex["image/encoded"] = tf.sparse.to_dense(ex["image/encoded"])
    ex["question_type"] = tf.sparse.to_dense(ex["question_type"])
    ex["visual_indices"] = tf.sparse.to_dense(ex["visual_indices"])
    return ex


def _decode_bytes_to_pil(img_bytes: bytes) -> Image.Image:
    # TF decode_image would produce ndarray; PIL handles encoded PNG/JPG directly.
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


# -------------------------
# Shard writer + merge
# -------------------------
def part_path(out_dir: str, shard_index: int) -> str:
    return os.path.join(out_dir, f"samples.part{shard_index:04d}.jsonl")


def merge_parts(out_dir: str, num_shards: int, final_name: str = "samples.jsonl", delete_parts: bool = False) -> str:
    final_path = os.path.join(out_dir, final_name)
    tmp_path = final_path + ".tmp"

    with open(tmp_path, "w", encoding="utf-8") as w:
        for si in range(num_shards):
            p = part_path(out_dir, si)
            if not os.path.exists(p):
                # allow missing shards (maybe some failed); skip silently
                continue
            with open(p, "r", encoding="utf-8") as r:
                shutil.copyfileobj(r, w)

    os.replace(tmp_path, final_path)

    if delete_parts:
        for si in range(num_shards):
            p = part_path(out_dir, si)
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

    return final_path


# -------------------------
# Main preprocess
# -------------------------
def preprocess_erqa(
    tfrecord_path: str,
    *,
    out_dir: str,
    img_dir: str,
    split: str,
    shard_index: int,
    num_shards: int,
    max_images_per_sample: int,
    max_image_side: int,
    image_format: str,
    limit: int,
):
    ensure_dir(out_dir)
    ensure_dir(img_dir)

    ds = tf.data.TFRecordDataset(tfrecord_path).map(_erqa_parse_example, num_parallel_calls=tf.data.AUTOTUNE)
    if num_shards > 1:
        ds = ds.shard(num_shards=num_shards, index=shard_index)

    out_jsonl = part_path(out_dir, shard_index)
    n_written = 0
    n_skipped = 0

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for i, ex in enumerate(tqdm(ds, desc=f"ERQA shard {shard_index}/{num_shards}", dynamic_ncols=True)):
            if limit and i >= limit:
                break

            try:
                question = ex["question"].numpy().decode("utf-8", errors="ignore")
                answer = ex["answer"].numpy().decode("utf-8", errors="ignore")

                qtypes = [qt.decode("utf-8", errors="ignore") for qt in ex["question_type"].numpy().tolist()]
                vis_idx = [int(x) for x in ex["visual_indices"].numpy().tolist()]

                images_encoded = ex["image/encoded"].numpy().tolist()
                images_encoded = images_encoded[:max_images_per_sample]

                uid = stable_hash(
                    {
                        "benchmark": "ERQA",
                        "split": split,
                        "tfrecord": os.path.basename(tfrecord_path),
                        "shard_index": shard_index,
                        "local_i": i,
                        "question": question,
                    }
                )[:16]
                uid_safe = safe_filename(uid)

                img_paths: List[str] = []
                for j, img_bytes in enumerate(images_encoded):
                    im = _decode_bytes_to_pil(img_bytes)
                    im = resize_max_side(im, max_image_side)
                    fn = f"{uid_safe}__img{j:02d}.{image_format}"
                    p = os.path.join(img_dir, fn)
                    if not os.path.exists(p):
                        save_image(im, p, image_format)
                    img_paths.append(p)

                # If no images, skip (optional; can keep if you want)
                if len(img_paths) == 0:
                    n_skipped += 1
                    continue

                rec = {
                    "uid": uid,
                    "benchmark": "ERQA",
                    "split": split,
                    "question": question,
                    "answer": answer,
                    "source_images": img_paths,
                    "meta": {
                        "question_type": qtypes,
                        "visual_indices": vis_idx,
                        "num_images": len(images_encoded),
                        "tfrecord": os.path.basename(tfrecord_path),
                        "shard_index": shard_index,
                        "num_shards": num_shards,
                    },
                }

                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1

            except Exception:
                # You asked: skip -> do not write anything
                n_skipped += 1
                continue

    print(f"[ERQA shard {shard_index}] wrote={n_written} skipped={n_skipped} -> {out_jsonl}")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--tfrecord", default="", help="Path to erqa.tfrecord (required unless --merge_parts)")
    ap.add_argument("--split", default="test")

    ap.add_argument("--out_root", required=True, help="Root output dir (e.g. data/processed)")
    ap.add_argument("--out_name", default="ERQA", help="Benchmark name folder (default: ERQA)")

    ap.add_argument("--max_image_side", type=int, default=1024)
    ap.add_argument("--image_format", default="png", choices=["png", "jpg", "jpeg", "webp"])
    ap.add_argument("--max_images_per_sample", type=int, default=8)

    ap.add_argument("--limit", type=int, default=0)

    # Sharding: run N separate jobs with different shard_index
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)

    # Merge mode
    ap.add_argument("--merge_parts", action="store_true", help="Merge samples.part*.jsonl into samples.jsonl")
    ap.add_argument("--delete_parts", action="store_true", help="Delete part files after merge")

    args = ap.parse_args()

    out_dir = os.path.join(args.out_root, args.out_name, args.split)
    img_dir = os.path.join(out_dir, "images")
    ensure_dir(out_dir)
    ensure_dir(img_dir)

    if args.merge_parts:
        merged = merge_parts(out_dir, num_shards=args.num_shards, final_name="samples.jsonl", delete_parts=args.delete_parts)
        print(f"[ERQA merge] -> {merged}")
        print(f"[ERQA merge] images -> {img_dir}")
        return

    if not args.tfrecord:
        raise ValueError("--tfrecord is required unless --merge_parts is set.")

    tfrecord_path = args.tfrecord
    if os.path.isdir(tfrecord_path):
        cands = sorted(glob.glob(os.path.join(tfrecord_path, "*.tfrecord")))
        if not cands:
            raise FileNotFoundError(f"No *.tfrecord under {tfrecord_path}")
        tfrecord_path = cands[0]

    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(f"--shard_index must be in [0, {args.num_shards-1}]")

    preprocess_erqa(
        tfrecord_path=tfrecord_path,
        out_dir=out_dir,
        img_dir=img_dir,
        split=args.split,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        max_images_per_sample=args.max_images_per_sample,
        max_image_side=args.max_image_side,
        image_format=args.image_format,
        limit=args.limit,
    )

    print(f"[ERQA done] out_dir={out_dir}")
    print(f"[ERQA done] img_dir={img_dir}")


if __name__ == "__main__":
    main()
