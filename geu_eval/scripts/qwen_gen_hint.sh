#!/usr/bin/env bash
set -e

accelerate launch --num_processes 8 src/batched_gen_hint.py \
  --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
  --input_jsonl ${DATA_ROOT:-data/processed}/ChartQAPro/test/samples.jsonl \
  --out_dir runs/infer/stepwise/qwen3vl_8b_genhint/chartqapro_v2 \
  --batch_size 16 \
  --max_tokens 1024 \
  --temperature 0.1 \
  --top_p 1.0 \
  --delete_shards \
  --resume