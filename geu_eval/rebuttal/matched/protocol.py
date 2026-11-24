"""Matched-turn ablations. Crop eligibility is decided before answer generation."""

import hashlib
import json
from pathlib import Path
import re

PLAN = (
    "You will be given a question and one or more input images. Do NOT answer the question yet.\n"
    "An external tool can generate ONE helper image, but it can ONLY take the FIRST image as the init image.\n"
    "So your instruction must describe how to edit the FIRST image into a helper image.\n"
    "If there are multiple images, you may use them as reference, but the helper must be generated from the FIRST image.\n"
    "Write a SHORT instruction for generating the helper image.\n"
    "Return ONLY the instruction text.\n\n"
)
PRESERVE = (
    "The helper image must preserve the evidence needed to answer the original question. "
    "Explicitly instruct the editor to retain all task-relevant objects, attributes, text, numbers, "
    "labels, scales, geometric and spatial relations. Do not invent, alter, or remove these facts "
    "or encode a guessed answer. If simplifying the image, preserve the information needed to verify the answer.\n\n"
)
FINAL = (
    "Now answer the original question. Use evidence from the original input image(s) in the first turn. "
    "An additional helper image may be provided in this turn; if present, consider it together with the originals. "
    "The preceding planning hint is an instruction, not a ground-truth answer. "
    "Follow the original question's answer-format instructions. Return only the final answer."
)
GROUND = (
    "Convert an image-edit instruction into crop coordinates. The attached image is the FIRST original image. "
    "Do not answer any visual question.\n"
    'Output JSON: {"eligible": boolean, "bbox": [left, top, right, bottom] or null, "reason": "short explanation"}.\n'
    "eligible=true only for an explicit request to crop, zoom into, magnify, or show a close-up of this image. "
    "A request to redraw, highlight, reconstruct a scene, or enlarge a physical object alone is not eligible. "
    'A prohibition such as "do not crop" is not eligible.\n'
    "Use Qwen relative INTEGER coordinates from 0 to 1000: (0,0) is the FULL image top-left and (1000,1000) its bottom-right. "
    "Explicit coordinates uniquely define the crop: copy them exactly; no object name or visual anchor is needed. "
    'For example "crop the central half" has bbox [250,250,750,750]. '
    "For a named object, inspect the image and return the bounding region containing that object and the context "
    "requested by the instruction. Do not change any pixels except by cropping and resizing. "
    "If an explicitly requested object cannot be located, return eligible=true and bbox=null for manual review. "
    "For non-crop instructions return eligible=false and bbox=null.\n"
    "Existing edit instruction:\n"
)
CONDITIONS = (
    "baseline",
    "hint_only",
    "duplicate_original",
    "generated",
    "preserve_hint_only",
    "preserve_generated",
    "crop_zoom",
)


def build_eval_prompt(sample):
    # Identical templates to batched_gen_hint.py, without importing its legacy model class.
    if sample["benchmark"] == "ChartQAPro":
        from prompts.chartqapro_prompts import build_chartqapro_prompt_template

        return build_chartqapro_prompt_template(
            qtype=sample["meta"]["question_type"], question=sample["question"]
        )
    if sample["benchmark"] == "RoboSpatial":
        from prompts.robospatial_prompts import build_robospatial_prompt_template

        return build_robospatial_prompt_template(question=sample["question"])
    if sample["benchmark"] == "VSTAR":
        return sample["question"]
    raise ValueError("Unexpected benchmark")


def read(path):
    path = Path(path)
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    temp.replace(path)


def append(path, row):
    with Path(path).open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def keyed(rows, keys=("uid",)):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in result:
            raise ValueError(f"Duplicate record: {key}")
        result[key] = row
    return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def crop_candidate(hint):
    return bool(re.search(r"\b(crop\w*|zoom\w*|magnif\w*|enlarg\w*|close[ -]?up\w*)\b", hint, re.I))


def parse_ground(text):
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    obj = json.loads(raw)
    if type(obj.get("eligible")) is not bool or not isinstance(obj.get("reason"), str):
        raise ValueError("Invalid grounding schema")
    if obj["eligible"]:
        box = obj.get("bbox")
        if box is None:
            raise ValueError("Explicit crop request not localized; manual review required")
        if not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) for v in box):
            raise ValueError("Invalid bbox")
        x0, y0, x1, y1 = box
        if any(int(v) != v for v in box) or not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
            raise ValueError("Invalid bbox bounds")
        obj["bbox_1000"] = box
        obj["bbox"] = [v / 1000 for v in box]
        obj["coordinate_system"] = "Qwen normalized integer 0..1000; converted to fractions for PIL"
    return obj


def make_crop(source, bbox, output):
    from PIL import Image
    import math

    with Image.open(source) as opened:
        im = opened.convert("RGB")
    w, h = im.size
    x0, y0, x1, y1 = bbox
    pixels = (math.floor(x0 * w), math.floor(y0 * h), math.ceil(x1 * w), math.ceil(y1 * h))
    crop = im.crop(pixels)
    scale = 1024 / max(crop.size)
    crop = crop.resize(
        (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.BICUBIC
    )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    crop.save(output)
    return {
        "pixel_bbox": pixels,
        "original_size": [w, h],
        "output_size": list(crop.size),
        "interpolation": "bicubic",
        "output_image": str(output),
    }


def messages(row, condition, helper=None):
    prefix = PLAN + (PRESERVE if condition.startswith("preserve_") else "")
    originals = [{"type": "image", "image": p} for p in row["source_images"]]
    if condition == "baseline":
        return [
            {
                "role": "user",
                "content": originals
                + [{"type": "text", "text": row["eval_prompt"] + "\n\nReturn only the final answer."}],
            }
        ]
    hint = row["preserve_hint"] if condition.startswith("preserve_") else row["hint"]
    last = ([{"type": "image", "image": helper}] if helper else []) + [{"type": "text", "text": FINAL}]
    return [
        {"role": "user", "content": originals + [{"type": "text", "text": prefix + row["eval_prompt"]}]},
        {"role": "assistant", "content": [{"type": "text", "text": hint}]},
        {"role": "user", "content": last},
    ]
