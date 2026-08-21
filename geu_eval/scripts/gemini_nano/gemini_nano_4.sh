#!/usr/bin/env bash
# =============================================================================
# run_interleave_g4.sh  —  Group 4  (1705 samples, 295 RPD headroom)
#   visuallogic (1000) + erqa (400) + robospatial_compatibility (105)
#   + emma_coding (100) + emma_physics (100)
# =============================================================================
set -euo pipefail

export VLM_GEMINI_API_KEY="${VLM_GEMINI_API_KEY:?Set VLM_GEMINI_API_KEY}"
export GEN_GEMINI_API_KEY="${GEN_GEMINI_API_KEY:?Set GEN_GEMINI_API_KEY}"

VLM_MODEL="gemini-3-flash-preview"
GEN_MODEL="gemini-2.5-flash-image"

VLM_RPM=800;  VLM_CONCURRENCY=16;  VLM_RETRIES=4
GEN_RPM=400;  GEN_CONCURRENCY=4;   GEN_RETRIES=3

SCRIPT="src/interleave_unified.py"
DATA_ROOT="${DATA_ROOT:-data/processed}"
OUT_ROOT="runs_new/interleave/gemini_flash_nanabana"
LIMIT="${LIMIT:-0}"

run_one() {
    local subpath="$1" suffix="$2"
    echo && echo "=== ${suffix} (${subpath}) ==="
    local limit_flag=""
    [ "${LIMIT}" -gt 0 ] && limit_flag="--limit ${LIMIT}"
    python "${SCRIPT}" \
        --vlm_backend api --vlm_provider gemini --vlm_model "${VLM_MODEL}" \
        --vlm_api_concurrency "${VLM_CONCURRENCY}" --vlm_api_rpm "${VLM_RPM}" \
        --vlm_api_retries "${VLM_RETRIES}" \
        --gen_backend api --api_gen_model "${GEN_MODEL}" \
        --api_gen_concurrency "${GEN_CONCURRENCY}" --api_gen_rpm "${GEN_RPM}" \
        --api_gen_retries "${GEN_RETRIES}" \
        --input_jsonl "${DATA_ROOT}/${subpath}/samples.jsonl" \
        --out_dir     "${OUT_ROOT}/${suffix}" \
        --batch_size 16 \
        --max_tokens_plan 2048 \
        --max_tokens_final 8192 \
        --temperature 0.1 --max_images 10 --seed 42 --seed_base 1234 \
        --resume --delete_shards \
        ${limit_flag}
}

# G4: 1705 samples  |  RPD headroom: 295
# run_one "VisualLogic/test"              "visuallogic"

# run_one "EMMA_PHYSICS/test"             "emma_physics"

# run_one "EMMA_CODING/test"              "emma_coding"
run_one "ERQA/test"                     "erqa"
run_one "RoboSpatial/compatibility"     "robospatial_compatibility"
run_one "RoboSpatial/context"     "robospatial_context"
run_one "Rover/test"              "rover"
# run_one "VisualLogic/test"              "visuallogic"


echo && echo "Group 4 done → ${OUT_ROOT}"