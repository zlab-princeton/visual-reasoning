"""Reuse local Qwen answer batching with the original interleave final prompt."""

import local_stage3_ablation as engine


def original_prompt(eval_prompt, condition, hint):
    if condition == "base":
        return eval_prompt + "\n\nReturn only the final answer."
    assert condition == "visual"
    return (
        eval_prompt + "\n\n"
        "You will see (A) the ORIGINAL input image(s) and (B) an OPTIONAL GENERATED helper image.\n"
        "Answer using evidence from all provided image(s).\n"
        "\nReturn only the final answer."
    )


engine.build_prompt = original_prompt
if __name__ == "__main__":
    engine.main()
