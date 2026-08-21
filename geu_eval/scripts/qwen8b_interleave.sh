#!/usr/bin/env bash
# interleave_qwen3vl8b_sd35_and_flux_firstimg.sh
set -euo pipefail

VLM=${CKPT_ROOT:-ckpt}/Qwen3-VL-8B-Instruct
ROOT=${DATA_ROOT:-data/processed}

SD35=${CKPT_ROOT:-ckpt}/stable-diffusion-3.5-large
FLUX=${CKPT_ROOT:-ckpt}/FLUX.1-Kontext-dev

COMMON_VLM_ARGS=(
  --vlm "$VLM"
  --batch_size 4
  --max_tokens_plan 256
  --max_tokens_final 1024
  --max_images 10
  --dtype bf16
  --resume
  --delete_shards
)

run_sd35 () {
  local IN_JSONL="$1"
  local OUT_DIR="$2"
  accelerate launch --num_processes 8 src/batched_interleave.py \
    "${COMMON_VLM_ARGS[@]}" \
    --input_jsonl "$IN_JSONL" \
    --out_dir "$OUT_DIR" \
    --gen_backend sd3.5 \
    --gen_model "$SD35" \
    --sd35_use_t5 \
    --sd35_steps 28 --sd35_strength 0.6 --sd35_guidance 5.0 \
    --sd35_short_prompt "edit only, preserve composition" \
    --sd35_max_sequence_length 512
}

run_flux () {
  local IN_JSONL="$1"
  local OUT_DIR="$2"
  accelerate launch --num_processes 8 src/batched_interleave.py \
    "${COMMON_VLM_ARGS[@]}" \
    --input_jsonl "$IN_JSONL" \
    --out_dir "$OUT_DIR" \
    --gen_backend flux \
    --gen_model "$FLUX" \
    --flux_use_t5 \
    --flux_steps 24 --flux_guidance 2.5 --flux_true_cfg_scale 1.0
}

# ---------------------------
# SD3.5 runs (8B)
# ---------------------------
# run_sd35 "$ROOT/ChartQAPro/test/samples.jsonl"            runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/chartqapro
# run_sd35 "$ROOT/EmbSpatial/test/samples.jsonl"           runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/embspatial
# run_sd35 "$ROOT/EMMA_CHEMISTRY/test/samples.jsonl"       runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/emma_chemistry
# run_sd35 "$ROOT/EMMA_MATH/test/samples.jsonl"            runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/emma_math
# run_sd35 "$ROOT/EMMA_PHYSICS/test/samples.jsonl"         runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/emma_physics
run_sd35 "$ROOT/EMMA_CODING/test/samples.jsonl"          runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/emma_coding
run_sd35 "$ROOT/ERQA/test/samples.jsonl"                 runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/erqa
run_sd35 "$ROOT/MathVista/testmini/samples.jsonl"        runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/mathvista
run_sd35 "$ROOT/RealUnify/test/samples.jsonl"            runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/realunify
run_sd35 "$ROOT/RoboSpatial/configuration/samples.jsonl" runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/robospatial_configuration
run_sd35 "$ROOT/RoboSpatial/compatibility/samples.jsonl" runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/robospatial_compatibility
run_sd35 "$ROOT/RoboSpatial/context/samples.jsonl"       runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/robospatial_context
run_sd35 "$ROOT/Rover/test/samples.jsonl"                runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/rover
run_sd35 "$ROOT/SAT/SAT_test/samples.jsonl"              runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/sat
run_sd35 "$ROOT/VisualLogic/test/samples.jsonl"          runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/visualogic
run_sd35 "$ROOT/VisualPuzzles/test/samples.jsonl"        runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/visualpuzzles
run_sd35 "$ROOT/VSTAR/test/samples.jsonl"                runs/infer/interleave_v2/qwen3vl8b_sd35_firstimg/vstar

# ---------------------------
# FLUX runs (8B)
# ---------------------------
run_flux "$ROOT/ChartQAPro/test/samples.jsonl"            runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/chartqapro
run_flux "$ROOT/EmbSpatial/test/samples.jsonl"           runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/embspatial
run_flux "$ROOT/EMMA_CHEMISTRY/test/samples.jsonl"       runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/emma_chemistry
run_flux "$ROOT/EMMA_MATH/test/samples.jsonl"            runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/emma_math
run_flux "$ROOT/EMMA_PHYSICS/test/samples.jsonl"         runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/emma_physics
run_flux "$ROOT/EMMA_CODING/test/samples.jsonl"          runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/emma_coding
run_flux "$ROOT/ERQA/test/samples.jsonl"                 runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/erqa
run_flux "$ROOT/MathVista/testmini/samples.jsonl"        runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/mathvista
run_flux "$ROOT/RealUnify/test/samples.jsonl"            runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/realunify
run_flux "$ROOT/RoboSpatial/configuration/samples.jsonl" runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/robospatial_configuration
run_flux "$ROOT/RoboSpatial/compatibility/samples.jsonl" runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/robospatial_compatibility
run_flux "$ROOT/RoboSpatial/context/samples.jsonl"       runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/robospatial_context
run_flux "$ROOT/Rover/test/samples.jsonl"                runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/rover
run_flux "$ROOT/SAT/SAT_test/samples.jsonl"              runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/sat
run_flux "$ROOT/VisualLogic/test/samples.jsonl"          runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/visualogic
run_flux "$ROOT/VisualPuzzles/test/samples.jsonl"        runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/visualpuzzles
run_flux "$ROOT/VSTAR/test/samples.jsonl"                runs/infer/interleave_v2/qwen3vl8b_flux_firstimg/vstar
