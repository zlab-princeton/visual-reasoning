"""Plan once, localize explicit crop requests, or answer matched conversations."""

import argparse
import json
from pathlib import Path
import time
from protocol import *


class VLM:
    def __init__(self, model):
        import torch
        import transformers

        self.torch = torch
        if not hasattr(transformers, "AutoModelForVision2Seq"):
            transformers.AutoModelForVision2Seq = transformers.AutoModelForImageTextToText
        self.processor = transformers.AutoProcessor.from_pretrained(model, padding_side="left")
        self.model = (
            transformers.AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16)
            .to("cuda")
            .eval()
        )

    def call(self, conversation, limit):
        from PIL import Image

        prompt = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        images = []
        for msg in conversation:
            for item in msg["content"]:
                if item["type"] == "image":
                    with Image.open(item["image"]) as im:
                        images.append(im.convert("RGB"))
        inp = self.processor(text=[prompt], images=images or None, return_tensors="pt", padding=True)
        inp.pop("token_type_ids", None)
        inp = {k: v.to("cuda") for k, v in inp.items()}
        start = time.monotonic()
        with self.torch.inference_mode():
            ids = self.model.generate(**inp, max_new_tokens=limit, do_sample=False, use_cache=True)
        n = inp["input_ids"].shape[1]
        text = self.processor.batch_decode(ids[:, n:], skip_special_tokens=True)[0].strip()
        usage = {
            "input_tokens": n,
            "output_tokens": ids.shape[1] - n,
            "seconds": time.monotonic() - start,
            "max_new_tokens": limit,
            "hit_token_limit": ids.shape[1] - n >= limit,
        }
        if not text:
            raise ValueError("Empty model response; not counted as incorrect")
        return text, usage


def user(images, text):
    return [
        {
            "role": "user",
            "content": [{"type": "image", "image": x} for x in images] + [{"type": "text", "text": text}],
        }
    ]


def plan(cfg, spec, out, model):
    samples = read(spec["samples"])
    existing = keyed(read(out / "plans.jsonl"))
    cached = keyed(read(spec["reuse"]) if spec.get("reuse") else [])
    for sample in samples:
        uid = sample["uid"]
        if (uid,) in existing:
            continue
        q = build_eval_prompt(sample)
        row = {**sample, "eval_prompt": q}
        old = cached.get((uid,))
        if old:
            if old["eval_prompt"] != q or old["source_images"] != row["source_images"]:
                raise ValueError(f"Reuse input mismatch {uid}")
            hint = old["hint"]
            usage = {"reused_from": old["provenance"]}
        else:
            hint, usage = model.call(user(row["source_images"], PLAN + q), 256)
        preserve, pu = model.call(user(row["source_images"], PLAN + PRESERVE + q), 256)
        row.update(hint=hint, preserve_hint=preserve, hint_usage=usage, preserve_hint_usage=pu)
        if old:
            row["reused_image"] = old["output_image"]
        append(out / "plans.jsonl", row)
        print(json.dumps({"stage": "plan", "uid": uid}), flush=True)
    plans = read(out / "plans.jsonl")
    assert set(keyed(plans)) == set(keyed(samples))
    existing = keyed(read(out / "crops.jsonl"))
    for row in plans:
        uid = row["uid"]
        if (uid,) in existing:
            continue
        if crop_candidate(row["hint"]):
            text, usage = model.call(user([row["source_images"][0]], GROUND + row["hint"]), 512)
            try:
                decision = parse_ground(text)
            except ValueError:
                append(
                    out / "grounding_errors.jsonl",
                    {"uid": uid, "raw_output": text, "hint": row["hint"], "usage": usage},
                )
                raise
            decision.update(raw_output=text, usage=usage)
        else:
            decision = {
                "eligible": False,
                "bbox": None,
                "reason": "No explicit crop/zoom vocabulary in fixed hint",
            }
        decision.update(uid=uid, hint=row["hint"])
        if decision["eligible"]:
            decision.update(
                make_crop(row["source_images"][0], decision["bbox"], out / "crops" / f"{uid}.png")
            )
        append(out / "crops.jsonl", decision)
    # One separate, non-evaluation fixture verifies the localization/crop branch even if the pilot has no crop hint.
    if cfg.get("pilot"):
        sample = plans[0]
        text, usage = model.call(
            user(
                [sample["source_images"][0]],
                GROUND
                + "Crop the first image to rectangle [250, 250, 750, 750] using the 0-1000 coordinate system, then zoom that crop to fill the view.",
            ),
            512,
        )
        (out / "fixture_raw.json").write_text(
            json.dumps({"excluded_from_evaluation": True, "raw_output": text, "usage": usage}, indent=2)
        )
        decision = parse_ground(text)
        assert decision["eligible"]
        assert decision["bbox"] == [0.25, 0.25, 0.75, 0.75], "Explicit coordinates not preserved"
        decision.update(make_crop(sample["source_images"][0], decision["bbox"], out / "fixture_crop.png"))
        (out / "fixture.json").write_text(
            json.dumps({"excluded_from_evaluation": True, "decision": decision, "usage": usage}, indent=2)
        )
        if sample["benchmark"] == "VSTAR":
            text, usage = model.call(
                user(
                    [sample["source_images"][0]],
                    GROUND + "Crop and zoom in on the gloved hand, keeping the complete hand visible.",
                ),
                512,
            )
            (out / "fixture_object_raw.json").write_text(
                json.dumps({"excluded_from_evaluation": True, "raw_output": text, "usage": usage}, indent=2)
            )
            decision = parse_ground(text)
            assert decision["eligible"]
            decision.update(
                make_crop(sample["source_images"][0], decision["bbox"], out / "fixture_object_crop.png")
            )
            (out / "fixture_object.json").write_text(
                json.dumps({"excluded_from_evaluation": True, "decision": decision}, indent=2)
            )


def answer(cfg, spec, out, model):
    plans = read(out / "plans.jsonl")
    crops = keyed(read(out / "crops.jsonl"))
    normal = keyed(read(out / "normal_images.jsonl"))
    preserve = keyed(read(out / "preserve_images.jsonl"))
    done = keyed(read(out / "answers.jsonl"), ("uid", "condition"))
    for row in plans:
        uid = row["uid"]
        for condition in CONDITIONS:
            if condition == "crop_zoom" and not crops[(uid,)]["eligible"]:
                continue
            if (uid, condition) in done:
                continue
            helper = None
            if condition == "generated":
                helper = normal[(uid,)]["output_image"]
            elif condition == "preserve_generated":
                helper = preserve[(uid,)]["output_image"]
            elif condition == "duplicate_original":
                helper = row["source_images"][0]
            elif condition == "crop_zoom":
                helper = crops[(uid,)]["output_image"]
            conversation = messages(row, condition, helper)
            pred, usage = model.call(conversation, 1024)
            record = {
                **row,
                "condition": condition,
                "pred": pred,
                "helper_image": helper,
                "usage": usage,
                "messages": conversation,
                "crop_eligible": crops[(uid,)]["eligible"],
                "error": None,
            }
            append(out / "answers.jsonl", record)
            print(json.dumps({"stage": "answer", "uid": uid, "condition": condition}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--shard", required=True)
    p.add_argument("--stage", choices=["plan", "answer"], required=True)
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    spec = cfg["shards"][a.shard]
    out = Path(cfg["out_root"]) / a.shard
    out.mkdir(parents=True, exist_ok=True)
    model = VLM(cfg["vlm"])
    if a.stage == "plan":
        plan(cfg, spec, out, model)
    else:
        answer(cfg, spec, out, model)
