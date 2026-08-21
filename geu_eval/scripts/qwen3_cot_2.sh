#!/usr/bin/env bash
set -e


#robospatial
accelerate launch --num_processes 8 src/batched_inference_cot.py \
  --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
  --input_jsonl ${DATA_ROOT:-data/processed}/RoboSpatial/configuration/samples.jsonl \
  --out_dir runs/infer/cot/qwen3vl_8b_robospatial_configuration \
  --batch_size 16 \
  --max_tokens 2048 \
  --temperature 0.1 \
  --top_p 1.0 \
  --resume \
  --delete_shards

accelerate launch --num_processes 8 src/batched_inference_cot.py \
  --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
  --input_jsonl ${DATA_ROOT:-data/processed}/RoboSpatial/compatibility/samples.jsonl \
  --out_dir runs/infer/cot/qwen3vl_8b_robospatial_compatibility \
  --batch_size 16 \
  --max_tokens 2048 \
  --temperature 0.1 \
  --top_p 1.0 \
  --resume \
  --delete_shards

accelerate launch --num_processes 8 src/batched_inference_cot.py \
  --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
  --input_jsonl ${DATA_ROOT:-data/processed}/RoboSpatial/context/samples.jsonl \
  --out_dir runs/infer/cot/qwen3vl_8b_robospatial_context \
  --batch_size 16 \
  --max_tokens 2048 \
  --temperature 0.1 \
  --top_p 1.0 \
  --resume \
  --delete_shards


#rover
accelerate launch --num_processes 8 src/batched_inference_cot.py \
  --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
  --input_jsonl ${DATA_ROOT:-data/processed}/Rover/test/samples.jsonl \
  --out_dir runs/infer/cot/qwen3vl_8b_rover \
  --batch_size 16 \
  --max_tokens 2048 \
  --temperature 0.1 \
  --top_p 1.0 \
  --resume \
  --delete_shards

#sat
accelerate launch --num_processes 8 src/batched_inference_cot.py \
  --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
  --input_jsonl ${DATA_ROOT:-data/processed}/SAT/SAT_test/samples.jsonl \
  --out_dir runs/infer/cot/qwen3vl_8b_sat \
  --batch_size 16 \
  --max_tokens 2048 \
  --temperature 0.1 \
  --top_p 1.0 \
  --resume \
  --delete_shards

#visuallogic
accelerate launch --num_processes 8 src/batched_inference_cot.py \
  --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
  --input_jsonl ${DATA_ROOT:-data/processed}/VisualLogic/test/samples.jsonl \
  --out_dir runs/infer/cot/qwen3vl_8b_visualogic \
  --batch_size 16 \
  --max_tokens 2048 \
  --temperature 0.1 \
  --top_p 1.0 \
  --resume \
  --delete_shards

#visualpuzzles
accelerate launch --num_processes 8 src/batched_inference_cot.py \
  --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
  --input_jsonl ${DATA_ROOT:-data/processed}/VisualPuzzles/test/samples.jsonl \
  --out_dir runs/infer/cot/qwen3vl_8b_visualpuzzles \
  --batch_size 16 \
  --max_tokens 2048 \
  --temperature 0.1 \
  --top_p 1.0 \
  --resume \
  --delete_shards

#vstar
accelerate launch --num_processes 8 src/batched_inference_cot.py \
  --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
  --input_jsonl ${DATA_ROOT:-data/processed}/VSTAR/test/samples.jsonl \
  --out_dir runs/infer/cot/qwen3vl_8b_vstar \
  --batch_size 16 \
  --max_tokens 2048 \
  --temperature 0.1 \
  --top_p 1.0 \
  --resume \
  --delete_shards