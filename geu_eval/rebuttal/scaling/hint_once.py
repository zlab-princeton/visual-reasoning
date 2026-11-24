"""Original interleave planning instruction, executed once per sample."""

import transformers

if not hasattr(transformers, "AutoModelForVision2Seq"):
    transformers.AutoModelForVision2Seq = transformers.AutoModelForImageTextToText
import batched_gen_hint as engine

PREFIX = (
    "You will be given a question and one or more input images. Do NOT answer the question yet.\n"
    "An external tool can generate ONE helper image, but it can ONLY take the FIRST image as the init image.\n"
    "So your instruction must describe how to edit the FIRST image into a helper image.\n"
    "If there are multiple images, you may use them as reference, but the helper must be generated from the FIRST image.\n"
    "Write a SHORT instruction for generating the helper image.\n"
    "Return ONLY the instruction text.\n\n"
)
engine.wrap_as_gen_hint_task = lambda text: PREFIX + text
engine.extract_single_json = lambda text: (
    {"need_image": True, "hint": (text or "").strip()},
    "" if (text or "").strip() else "empty_hint",
)
# All runs use batch size 1; keep the decoder correct if batching is enabled later.
engine.decode_generated_only = lambda processor, output_ids, attention_mask: processor.batch_decode(
    output_ids[:, attention_mask.shape[1] :], skip_special_tokens=True
)
if __name__ == "__main__":
    engine.main()
