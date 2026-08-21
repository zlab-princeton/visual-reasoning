#!/usr/bin/env bash
# =============================================================================
# run_interleave_g2.sh  —  Group 2  (1687 samples, 313 RPD headroom)
#   visualpuzzles (1168) + vstar (191) + robospatial_configuration (123)
#   + sat (105) + emma_math (100)
# =============================================================================
set -euo pipefail

#pay
export VLM_GEMINI_API_KEY="${VLM_GEMINI_API_KEY:?Set VLM_GEMINI_API_KEY}"
export GEN_GEMINI_API_KEY="${GEN_GEMINI_API_KEY:?Set GEN_GEMINI_API_KEY}"


VLM_MODEL="gemini-3-flash-preview"
GEN_MODEL="gemini-2.5-flash-image"

VLM_RPM=1800; VLM_CONCURRENCY=32; VLM_RETRIES=4
GEN_RPM=500;  GEN_CONCURRENCY=8;  GEN_RETRIES=3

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
        --batch_size 32 \
        --max_tokens_plan 2048 \
        --max_tokens_final 8192 \
        --temperature 0.1 --max_images 10 --seed 42 --seed_base 1234 \
        --resume --delete_shards \
        ${limit_flag}
}

# G2: 1687 samples  |  RPD headroom: 313
run_one "VisualPuzzles/test"            "visualpuzzles"
run_one "VSTAR/test"                    "vstar"
run_one "RoboSpatial/configuration"     "robospatial_configuration"
run_one "SAT/SAT_test"                  "sat"
run_one "EMMA_MATH/test"                "emma_math"

echo && echo "Group 2 done → ${OUT_ROOT}"