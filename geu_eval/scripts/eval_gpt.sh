#!/usr/bin/env bash
set -euo pipefail

export OPENAI_API_KEY="${OPENAI_API_KEY:?Set OPENAI_API_KEY}"
RUNS_ROOT="${RUNS_ROOT:-runs}"
python src/llm_judge_eval.py \
  --input_jsonl ${RUNS_ROOT}/infer/text_only/qwen3vl_4b_chartqapro/outputs.all.jsonl \
  --out_jsonl ${RUNS_ROOT}/infer/text_only/qwen3vl_4b_chartqapro/judge_gpt.jsonl \
  --out_summary ${RUNS_ROOT}/infer/text_only/qwen3vl_4b_chartqapro/judge_gpt_summary.json \
  --model gpt-5-mini \
  --provider openai \
  --api_key "$OPENAI_API_KEY" \
  --resume
  # --root_dir ${RUNS_ROOT}/infer/cot \





#qwenvl 4b
# python src/llm_judge_eval.py \
#   --input_jsonl ${RUNS_ROOT}/infer/text_only/qwen3vl_4b_rover/outputs.all.jsonl \
#   --out_jsonl ${RUNS_ROOT}/rover/qwen3vl_4b_judge.jsonl \
#   --out_summary ${RUNS_ROOT}/rover/qwen3vl_4b_judge_summary.json \
#   --model gpt-5-mini \
#   --api_key "$GOOGLE_API_KEY" \
#   --max_concurrency 25

# #qwenvl 8b
# python src/llm_judge_eval.py \
#   --input_jsonl ${RUNS_ROOT}/infer/text_only/qwen3vl_8b_rover/outputs.all.jsonl \
#   --out_jsonl ${RUNS_ROOT}/rover/qwen3vl_8b_judge.jsonl \
#   --out_summary ${RUNS_ROOT}/rover/qwen3vl_8b_judge_summary.json \
#   --model gpt-5-mini \
#   --api_key "$GOOGLE_API_KEY" \
#   --max_concurrency 25

# #
# python src/llm_judge_eval.py \
#   --input_jsonl ${RUNS_ROOT}/infer/interleave_v2/glm46v_flux_firstimg/rover/outputs.all.jsonl \
#   --out_jsonl ${RUNS_ROOT}/rover/glm46v_flux_judge.jsonl \
#   --out_summary ${RUNS_ROOT}/rover/glm46v_flux_judge_summary.json \
#   --model gpt-5-mini \
#   --api_key "$GOOGLE_API_KEY" \
#   --max_concurrency 25


# python src/llm_judge_eval.py \
#   --input_jsonl ${RUNS_ROOT}/infer/interleave_v2/glm46v_sd35_firstimg/rover/outputs.all.jsonl \
#   --out_jsonl ${RUNS_ROOT}/rover/glm46v_sd35_judge.jsonl \
#   --out_summary ${RUNS_ROOT}/rover/glm46v_sd35_judge_summary.json \
#   --model gpt-5-mini \
#   --api_key "$GOOGLE_API_KEY" \
#   --max_concurrency 25


# python src/llm_judge_eval.py \
#   --input_jsonl ${RUNS_ROOT}/infer/interleave_v2/qwen3vl4b_flux_firstimg/rover/outputs.all.jsonl \
#   --out_jsonl ${RUNS_ROOT}/rover/qwen3vl4b_flux_judge.jsonl \
#   --out_summary ${RUNS_ROOT}/rover/qwen3vl4b_flux_judge_summary.json \
#   --model gpt-5-mini \
#   --api_key "$GOOGLE_API_KEY" \
#   --max_concurrency 25


# python src/llm_judge_eval.py \
#   --input_jsonl ${RUNS_ROOT}/infer/interleave_v2/qwen3vl4b_sd35_firstimg/rover/outputs.all.jsonl \
#   --out_jsonl ${RUNS_ROOT}/rover/qwen3vl4b_sd35_judge.jsonl \
#   --out_summary ${RUNS_ROOT}/rover/qwen3vl4b_sd35_judge_summary.json \
#   --model gpt-5-mini \
#   --api_key "$GOOGLE_API_KEY" \
#   --max_concurrency 25


# python src/llm_judge_eval.py \
#   --input_jsonl ${RUNS_ROOT}/infer/interleave_v2/qwen3vl8b_flux_firstimg/rover/outputs.all.jsonl \
#   --out_jsonl ${RUNS_ROOT}/rover/qwen3vl8b_flux_judge.jsonl \
#   --out_summary ${RUNS_ROOT}/rover/qwen3vl8b_flux_judge_summary.json \
#   --model gpt-5-mini \
#   --api_key "$GOOGLE_API_KEY" \
#   --max_concurrency 25


# python src/llm_judge_eval.py \
#   --input_jsonl ${RUNS_ROOT}/infer/interleave_v2/qwen3vl8b_sd35_firstimg/rover/outputs.all.jsonl \
#   --out_jsonl ${RUNS_ROOT}/rover/qwen3vl8b_sd35_judge.jsonl \
#   --out_summary ${RUNS_ROOT}/rover/qwen3vl8b_sd35_judge_summary.json \
#   --model gpt-5-mini \
#   --api_key "$GOOGLE_API_KEY" \
#   --max_concurrency 25