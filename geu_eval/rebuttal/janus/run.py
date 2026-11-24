"""Run Janus-Pro-7B with an image-conditioned generation prefix and per-question image seeds."""

import os, sys, json, time, hashlib, argparse, random, shutil, tempfile, gc
import collections, collections.abc

for _name in ("Mapping", "MutableMapping", "Sequence"):
    if not hasattr(collections, _name):
        setattr(collections, _name, getattr(collections.abc, _name))
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(os.environ["JANUS_RUN_ROOT"]).expanduser().resolve()
sys.path.insert(0, str(ROOT / "Janus"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "prompts"))
from chartqapro_prompts import build_chartqapro_prompt_template
from sat_prompts import build_sat_prompt_template
from rover_prompts import build_rover_prompt_template
from visualogic_prompts import build_visualogic_prompt_template
from visualpuzzles_prompts import build_visualpuzzles_prompt_template

COHORTS = {
    "full": ("data", ("VSTAR", "RoboSpatial", "MathVista"), 4096, 4),
    "remaining": (
        "data_remaining",
        ("ChartQAPro", "VisualLogic", "VisualPuzzles", "Rover", "SAT", "ERQA", "RoboSpatial_configuration"),
        16384,
        2,
    ),
}
from janus.models import VLChatProcessor, MultiModalityCausalLM
from transformers import AutoModelForCausalLM, AutoConfig

PLAN = (
    "You will be given a question and one or more input images. Do NOT answer the question yet.\n"
    "You can generate ONE helper image using the original image(s) as context.\n"
    "Write a SHORT instruction (1-2 sentences) for generating the helper image.\n"
    "Wrap your instruction in <instruction> tags. Do NOT answer the question yet.\n"
)
ANSWER = "Return only the final answer and wrap your final answer in \\boxed{}."
HELPER = "You will see (A) the ORIGINAL input image(s) and (B) a GENERATED helper image. Answer using evidence from all provided image(s)."


def msg(role, text, images=None):
    d = {"role": "<|" + role + "|>", "content": text}
    if images:
        d["images"] = images
    return d


def user(text, images):
    return msg("User", "\n".join(["<image_placeholder>"] * len(images)) + "\n" + text, images)


def question(s):
    q = s["question"]
    name = s["benchmark"]
    meta = s["meta"]
    if name in ("RoboSpatial", "RoboSpatial_configuration"):
        return "You are given a spatial understanding question based on the given image.\nQuestion: " + q
    if name == "ChartQAPro":
        return build_chartqapro_prompt_template(meta["question_type"], q)
    if name == "SAT":
        return build_sat_prompt_template(q, meta["options"])
    if name == "VisualLogic":
        return build_visualogic_prompt_template(q)
    if name == "VisualPuzzles":
        return build_visualpuzzles_prompt_template(q)
    if name == "Rover":
        return build_rover_prompt_template(q)
    return q


def planning(s):
    return (
        "Target question (reference only):\n<question>\n"
        + question(s)
        + "\n</question>\n\n"
        + PLAN
        + "The answer-format instructions inside the target question apply only to the later answering step. "
        "For this turn, output only <instruction>your helper-image generation instruction</instruction>."
    )


class Runner:
    def __init__(self, context_limit):
        self.context_limit = context_limit
        path = (ROOT / "model_path.txt").read_text(encoding="utf-8").strip()
        self.p = VLChatProcessor.from_pretrained(path)
        cfg = AutoConfig.from_pretrained(path)
        cfg.language_config._attn_implementation = "sdpa"
        # Sequentially stage weights: mmap reads on the shared filesystem were slow.
        # This changes storage only, not weights, precision, prompts, or decoding.
        with tempfile.TemporaryDirectory(prefix="janus-weights-") as local:
            needed = sum(p.stat().st_size for p in Path(path).iterdir() if p.is_file())
            load_path = path
            if shutil.disk_usage(local).free > needed + 2**30:

                def streaming_copy(src, dst):
                    # Avoid Linux sendfile's slow page-at-a-time NFS path.
                    with open(src, "rb") as source, open(dst, "wb") as target:
                        shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
                    return dst

                t = time.time()
                shutil.copytree(path, local, dirs_exist_ok=True, copy_function=streaming_copy)
                load_path = local
                print(
                    json.dumps({"checkpoint_staging_seconds": time.time() - t, "bytes": needed}), flush=True
                )
            else:
                print("Insufficient local disk; loading shared checkpoint", flush=True)
            self.m = (
                AutoModelForCausalLM.from_pretrained(
                    load_path,
                    config=cfg,
                    trust_remote_code=False,
                    local_files_only=True,
                    torch_dtype=torch.bfloat16,
                )
                .cuda()
                .eval()
            )
        self.t = self.p.tokenizer

    def pack(self, convs, generation=False):
        ps = []
        for conv in convs:
            images = [Image.open(x).convert("RGB") for m in conv for x in m.get("images", [])]
            if generation:
                prompt = (
                    self.p.apply_sft_template_for_multi_turn_prompts(
                        conversations=conv, sft_format=self.p.sft_format, system_prompt=""
                    )
                    + self.p.image_start_tag
                )
                p = self.p.process_one(prompt=prompt, images=images)
            else:
                p = self.p.process_one(conversations=conv, images=images)
            ps.append(p)
        b = self.p.batchify(ps).to(self.m.device)
        return b, self.m.prepare_inputs_embeds(**b)

    @torch.inference_mode()
    def text(self, convs, maximum=2048):
        b, e = self.pack(convs)
        budget = min(maximum, self.context_limit - e.shape[1])
        assert budget > 0, "Context exceeds native limit"
        out = self.m.language_model.generate(
            inputs_embeds=e,
            attention_mask=b.attention_mask,
            pad_token_id=self.t.eos_token_id,
            bos_token_id=self.t.bos_token_id,
            eos_token_id=self.t.eos_token_id,
            max_new_tokens=budget,
            do_sample=False,
            use_cache=True,
        )
        return self.t.batch_decode(out.cpu().tolist(), skip_special_tokens=True), {
            "input_padded_tokens": e.shape[1],
            "output_tokens": out.shape[1],
            "max_new_tokens": budget,
        }

    @torch.inference_mode()
    def generate(self, samples, hints):
        convs = [[user(h, s["source_images"]), msg("Assistant", "")] for s, h in zip(samples, hints)]
        b, e = self.pack(convs, True)
        B, L, _ = e.shape
        assert L + 576 <= self.context_limit, "Generation context exceeds native limit"
        # Official CFG drops all conditioning tokens except boundary tokens.
        ids = b.input_ids.clone()
        ids[:, 1:-1] = self.p.pad_id
        uncond = self.m.language_model.get_input_embeddings()(ids)
        e = torch.cat([e, uncond], 0)
        mask = torch.cat([b.attention_mask, b.attention_mask], 0)
        rngs = [
            torch.Generator(device="cuda").manual_seed(
                42 + int(hashlib.sha256(s["uid"].encode()).hexdigest()[:8], 16)
            )
            for s in samples
        ]
        cache = None
        tokens = []
        for i in range(576):
            pos = mask.long().cumsum(-1) - 1
            pos.masked_fill_(mask == 0, 0)
            out = self.m.language_model.model(
                inputs_embeds=e,
                attention_mask=mask,
                position_ids=pos if i == 0 else pos[:, -1:],
                past_key_values=cache,
                use_cache=True,
            )
            cache = out.past_key_values
            logits = self.m.gen_head(out.last_hidden_state[:, -1, :]).float()
            probs = torch.softmax(logits[B:] + 5 * (logits[:B] - logits[B:]), dim=-1)
            nxt = torch.stack([torch.multinomial(probs[j], 1, generator=rngs[j])[0] for j in range(B)])
            tokens.append(nxt)
            e = self.m.prepare_gen_img_embeds(torch.cat([nxt, nxt])).unsqueeze(1)
            mask = torch.cat([mask, torch.ones((2 * B, 1), device="cuda", dtype=mask.dtype)], 1)
        decoded = (
            self.m.gen_vision_model.decode_code(torch.stack(tokens, 1).int(), shape=[B, 8, 24, 24])
            .float()
            .cpu()
            .numpy()
            .transpose(0, 2, 3, 1)
        )
        return [Image.fromarray(np.clip((x + 1) * 127.5, 0, 255).astype("uint8")) for x in decoded]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=COHORTS)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--batch", type=int)
    parser.add_argument(
        "--limit", type=int, default=0, help="Smoke-test at most this many questions per task"
    )
    parser.add_argument("--tag", help="Override the output directory name")
    args = parser.parse_args()
    data_folder, names, context_limit, batch_size = COHORTS[args.cohort]
    if not 0 <= args.rank < args.world or args.limit < 0 or (args.batch is not None and args.batch < 1):
        parser.error("Check --rank, --world, --limit, and --batch")
    args.batch = args.batch or batch_size
    args.tag = args.tag or (args.cohort + "_smoke" if args.limit else args.cohort)
    torch.set_num_threads(4)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    samples = []
    for name in names:
        rs = [
            json.loads(x)
            for x in (ROOT / data_folder / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        if args.limit:
            rs = rs[: args.limit]
        samples += rs
    assert all(s["benchmark"] in names for s in samples)
    samples = samples[args.rank :: args.world]
    outdir = ROOT / "runs" / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "images").mkdir(exist_ok=True)
    outfile = outdir / f"outputs.rank{args.rank}.jsonl"
    done = (
        {json.loads(x)["uid"] for x in outfile.read_text(encoding="utf-8").splitlines()}
        if outfile.exists()
        else set()
    )
    samples = [s for s in samples if s["uid"] not in done]
    print(
        json.dumps(
            {"rank": args.rank, "remaining": len(samples), "batch": args.batch, "torch": torch.__version__}
        ),
        flush=True,
    )
    start = time.time()
    manifest = {
        "args": vars(args),
        "model_path": (ROOT / "model_path.txt").read_text(encoding="utf-8").strip(),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "plan_prompt": PLAN,
        "answer_prompt": ANSWER,
        "helper_prompt": HELPER,
        "attention": "sdpa",
        "generation_condition": "original_images_and_hint",
        "context_limit": context_limit,
        "benchmark_names": names,
        "data_manifest": json.loads((ROOT / data_folder / "manifest.json").read_text(encoding="utf-8")),
    }
    manifest_path = outdir / f"manifest.rank{args.rank}.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("Different run configuration; use a fresh output directory")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    if not samples:
        return
    r = Runner(context_limit)

    completed = 0

    def batch(ss):
        nonlocal completed
        t = time.time()
        baseline, bmeta = r.text(
            [[user(question(s) + "\n" + ANSWER, s["source_images"]), msg("Assistant", "")] for s in ss]
        )
        torch.cuda.synchronize()
        t1 = time.time()
        plans = [[user(planning(s), s["source_images"]), msg("Assistant", "")] for s in ss]
        hints, hmeta = r.text(plans)
        torch.cuda.synchronize()
        t2 = time.time()
        import re

        instructions = [
            (
                re.search(r"<instruction>(.*?)</instruction>", h, re.S).group(1).strip()
                if re.search(r"<instruction>(.*?)</instruction>", h, re.S)
                else h.strip()
            )
            for h in hints
        ]
        assert all(instructions), "Empty hint"
        ims = r.generate(ss, instructions)
        torch.cuda.synchronize()
        t3 = time.time()
        paths = []
        finalconvs = []
        for s, h, im in zip(ss, hints, ims):
            p = outdir / "images" / (s["uid"] + ".png")
            im.save(p)
            paths.append(str(p))
            finalconvs.append(
                [
                    user(planning(s), s["source_images"]),
                    msg("Assistant", h),
                    user(HELPER + "\n" + question(s) + "\n" + ANSWER, [str(p)]),
                    msg("Assistant", ""),
                ]
            )
        answers, fmeta = r.text(finalconvs)
        torch.cuda.synchronize()
        t4 = time.time()
        timing = {
            "baseline": t1 - t,
            "hint": t2 - t1,
            "generation": t3 - t2,
            "final": t4 - t3,
            "batch_seconds": t4 - t,
            "batch_size": len(ss),
        }
        with outfile.open("a", encoding="utf-8") as f:
            for s, b, h, instruction, p, pred in zip(ss, baseline, hints, instructions, paths, answers):
                record = s | {
                    "baseline_pred": b,
                    "gen_hint": h,
                    "generation_instruction": instruction,
                    "image_seed": 42 + int(hashlib.sha256(s["uid"].encode()).hexdigest()[:8], 16),
                    "output_image": p,
                    "pred": pred,
                    "eval_prompt": question(s),
                    "protocol": "janus_image_conditioned_prefix_v1",
                    "timing": timing,
                    "token_meta": {"baseline": bmeta, "hint": hmeta, "final": fmeta},
                }
                record["hint_has_instruction_tags"] = bool(
                    re.search(r"<instruction>\s*\S.*?</instruction>", h, re.S)
                )
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
        completed += len(ss)
        print(
            json.dumps(
                {
                    "rank": args.rank,
                    "done": completed,
                    "total": len(samples),
                    "timing": timing,
                    "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
                    "elapsed": time.time() - start,
                }
            ),
            flush=True,
        )

    def safe_batch(ss):
        failed = False
        try:
            batch(ss)
        except torch.OutOfMemoryError:
            if len(ss) == 1:
                raise
            failed = True
            print(json.dumps({"event": "oom_split", "uids": [x["uid"] for x in ss]}), flush=True)
        if failed:
            gc.collect()
            torch.cuda.empty_cache()
            mid = len(ss) // 2
            safe_batch(ss[:mid])
            safe_batch(ss[mid:])

    for offset in range(0, len(samples), args.batch):
        safe_batch(samples[offset : offset + args.batch])
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
