#!/usr/bin/env bash
# set -e

# GLM inference launcher (mirrors your Qwen script)
# Uses: src/batched_inference_glm.py
# NOTE: adjust --model to your local GLM checkpoint path or HF id.

GLM_MODEL=${CKPT_ROOT:-ckpt}/GLM-4.6V-Flash
# Example HF id alternative:
# GLM_MODEL=THUDM/GLM-4.1V-9B-Thinking

COMMON_ARGS="--model ${GLM_MODEL} \
  --batch_size 16 \
  --max_tokens 2048 \
  --temperature 0.1 \
  --top_p 1.0 \
  --resume \
  --delete_shards"

# ChartQAPro
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/ChartQAPro/test/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_chartqapro \
#   ${COMMON_ARGS}

# EmbSpatial
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/EmbSpatial/test/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_embspatial \
#   ${COMMON_ARGS}

# # EMMA Chemistry
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/EMMA_CHEMISTRY/test/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_emma_chemistry \
#   ${COMMON_ARGS}

# # EMMA Math
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/EMMA_MATH/test/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_emma_math \
#   ${COMMON_ARGS}

# # EMMA Physics
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/EMMA_PHYSICS/test/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_emma_physics \
#   ${COMMON_ARGS}

# # EMMA Coding
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/EMMA_CODING/test/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_emma_coding \
#   ${COMMON_ARGS}

# # ERQA
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/ERQA/test/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_erqa \
#   ${COMMON_ARGS}

# MathVista (testmini)
accelerate launch --num_processes 8 src/batched_inference_glm.py \
  --input_jsonl ${DATA_ROOT:-data/processed}/MathVista/testmini/samples.jsonl \
  --out_dir runs/infer/text_only/glm46v_mathvista \
  ${COMMON_ARGS}

# RealUnify
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/RealUnify/test/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_realunify \
#   ${COMMON_ARGS}

# # RoboSpatial - configuration
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/RoboSpatial/configuration/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_robospatial_configuration \
#   ${COMMON_ARGS}

# # RoboSpatial - compatibility
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/RoboSpatial/compatibility/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_robospatial_compatibility \
#   ${COMMON_ARGS}

# # RoboSpatial - context
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/RoboSpatial/context/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_robospatial_context \
#   ${COMMON_ARGS}

# # Rover
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/Rover/test/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_rover \
#   ${COMMON_ARGS}

# # SAT
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/SAT/SAT_test/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_sat \
#   ${COMMON_ARGS}

# # VisualLogic
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/VisualLogic/test/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_visualogic \
#   ${COMMON_ARGS}

# # VisualPuzzles
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/VisualPuzzles/test/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_visualpuzzles \
#   ${COMMON_ARGS}

# # VSTAR
# accelerate launch --num_processes 8 src/batched_inference_glm.py \
#   --input_jsonl ${DATA_ROOT:-data/processed}/VSTAR/test/samples.jsonl \
#   --out_dir runs/infer/text_only/glm46v_vstar \
#   ${COMMON_ARGS}
