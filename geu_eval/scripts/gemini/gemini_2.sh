#!/usr/bin/env bash
# =============================================================================
# run_text_g1.sh  —  Group 1  (1637 samples)
#   chartqapro (1637)
#
# VLM : Gemini 3 Flash Preview  (text-only, no image generation)
#
# Smoke-test (3 samples):
#   LIMIT=3 bash run_text_g1.sh
# Full run:
#   bash run_text_g1.sh
# =============================================================================
set -euo pipefail

# Credential removed; set VLM_GEMINI_API_KEY in the environment.
export VLM_GEMINI_API_KEY="${VLM_GEMINI_API_KEY:?Set VLM_GEMINI_API_KEY}"

MODEL="gemini-3-flash-preview"
API_RPM=800; API_CONCURRENCY=16

SCRIPT="src/text_unified.py"
DATA_ROOT="${DATA_ROOT:-data/processed}"
OUT_ROOT="runs_new/text_new/gemini_flash"
LIMIT="${LIMIT:-0}"

run_one() {
    local subpath="$1" suffix="$2"
    echo && echo "=== ${suffix} (${subpath}) ==="
    local limit_flag=""
    [ "${LIMIT}" -gt 0 ] && limit_flag="--limit ${LIMIT}"
    python "${SCRIPT}" \
        --backend api --provider gemini \
        --model "${MODEL}" \
        --gemini_api_key "${VLM_GEMINI_API_KEY}" \
        --api_rpm "${API_RPM}" \
        --api_concurrency "${API_CONCURRENCY}" \
        --input_jsonl "${DATA_ROOT}/${subpath}/samples.jsonl" \
        --out_dir     "${OUT_ROOT}/${suffix}" \
        --max_tokens  8192 \
        --temperature 0.1 --max_images 10 --seed 42 \
        --resume --retry_errors --delete_shards \
        ${limit_flag}
}

# G1: 1637 samples
# run_one "VisualLogic/test"              "visuallogic"
# run_one "ERQA/test"                     "erqa"
# run_one "ChartQAPro/test" "chartqapro"
# run_one "VisualPuzzles/test"            "visualpuzzles"

# run_one "VSTAR/test"                    "vstar"
run_one "RoboSpatial/configuration"     "robospatial_configuration"
# run_one "SAT/SAT_test"                  "sat"
# run_one "EMMA_MATH/test"                "emma_math"
# run_one "MathVista/testmini"        "mathvista"
# run_one "Rover/test"                "rover"
# run_one "RoboSpatial/context"       "robospatial_context"
# run_one "EMMA_CHEMISTRY/test"       "emma_chemistry"
# run_one "EMMA_CODING/test"              "emma_coding"
# run_one "RoboSpatial/compatibility"     "robospatial_compatibility"
# run_one "EMMA_PHYSICS/test"             "emma_physics"


echo && echo "Group 1 done → ${OUT_ROOT}"