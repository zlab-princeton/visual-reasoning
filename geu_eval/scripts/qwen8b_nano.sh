#!/usr/bin/env bash
set -e
export GOOGLE_API_KEY="${GOOGLE_API_KEY:?Set GOOGLE_API_KEY}"
# accelerate launch --num_processes 8 src/batched_interleave_nano.py \
#   --vlm ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --chat_format qwen \
#   --input_jsonl ${DATA_ROOT:-data/processed}/ChartQAPro/test/samples.jsonl \
#   --out_dir runs/infer/interleave/qwen3vl8b_nanobanana \
#   --batch_size 8 \
#   --max_tokens_plan 256 \
#   --max_tokens_final 1024 \
#   --nano_model gemini-2.5-flash-image \
#   --nano_concurrency 2 \
#   --nano_qps 0.5 \
#   --nano_retries 1 \
#   --nano_api_key "$GOOGLE_API_KEY" \
#   --resume --delete_shards

accelerate launch --num_processes 8 src/batched_interleave_nano.py \
  --vlm ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
  --chat_format qwen \
  --input_jsonl ${DATA_ROOT:-data/processed}/VisualLogic/test/samples.jsonl \
  --out_dir runs/infer/interleave/qwen3vl8b_nanobanana/visulogic \
  --batch_size 8 \
  --max_tokens_plan 256 \
  --max_tokens_final 1024 \
  --nano_model gemini-2.5-flash-image \
  --nano_concurrency 2 \
  --nano_qps 0.5 \
  --nano_retries 1 \
  --nano_api_key "$GOOGLE_API_KEY" \
  --resume --delete_shards