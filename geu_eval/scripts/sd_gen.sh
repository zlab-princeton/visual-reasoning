#!/usr/bin/env bash
set -e

# torchrun --nproc_per_node 8 src/batched_generation.py \
#   --model ${CKPT_ROOT:-ckpt}/stable-diffusion-3.5-large \
#   --input_jsonl ${RUNS_ROOT:-runs}/infer/stepwise/qwen3vl_8b_genhint/chartqapro_v2/outputs.all.jsonl \
#   --out_dir runs/infer/stepwise//qwen3vl8b_sd3.5/chartqapro_stage2 \
#   --batch_size 16 \
#   --size 768 \
#   --steps 28 \
#   --strength 0.6 \
#   --guidance 5.0 \
#   --seed_base 1234 \
#   --num_samples 1 \
#   --dtype bf16 \
#   --resume \
#   --always_generate \
#   --delete_shards

torchrun --nproc_per_node=8 src/batched_generation_flux.py \
  --model ${CKPT_ROOT:-ckpt}/FLUX.1-Kontext-dev \
  --input_jsonl ${RUNS_ROOT:-runs}/infer/stepwise/qwen3vl_8b_genhint/chartqapro_v2/outputs.all.jsonl \
  --out_dir runs/infer/stepwise/qwen3vl8b_flux/chartqapro_stage2 \
  --batch_size 16 \
  --size 768 \
  --steps 28 \
  --guidance 2.5 \
  --dtype bf16 \
  --resume \
  --always_generate \
  --delete_shards

