#!/usr/bin/env bash
set -e

accelerate launch --num_processes 8 src/batched_inference.py \
  --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
  --input_jsonl ${DATA_ROOT:-data/processed}/ChartQAPro/test/samples.jsonl \
  --out_dir runs/debug \
  --batch_size 16 \
  --max_tokens 2048 \
  --temperature 0.1 \
  --top_p 1.0 \
  --resume \
  --delete_shards

#embspatial
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/EmbSpatial/test/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_embspatial \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# #emma
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/EMMA_CHEMISTRY/test/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_emma_chemistry \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# #emma_math
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/EMMA_MATH/test/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_emma_math \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# #emma physics
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/EMMA_PHYSICS/test/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_emma_physics \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# #emma coding
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/EMMA_CODING/test/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_emma_coding \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# #erqa
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/ERQA/test/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_erqa \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# #MathVista
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/MathVista/testmini/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_mathvista \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# #realunify
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/RealUnify/test/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_realunify \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards


# #robospatial
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/RoboSpatial/configuration/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_robospatial_configuration \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/RoboSpatial/compatibility/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_robospatial_compatibility \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/RoboSpatial/context/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_robospatial_context \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# #rover
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/Rover/test/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_rover \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# #sat
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/SAT/SAT_test/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_sat \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# #visuallogic
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/VisualLogic/test/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_visualogic \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# #visualpuzzles
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/VisualPuzzles/test/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_visualpuzzles \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards

# #vstar
# accelerate launch --num_processes 8 src/batched_inference.py \
#   --model ${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct \
#   --input_jsonl ${DATA_ROOT:-data/processed}/VSTAR/test/samples.jsonl \
#   --out_dir runs/infer/text_only/qwen3vl_8b_vstar \
#   --batch_size 16 \
#   --max_tokens 2048 \
#   --temperature 0.1 \
#   --top_p 1.0 \
#   --resume \
#   --delete_shards