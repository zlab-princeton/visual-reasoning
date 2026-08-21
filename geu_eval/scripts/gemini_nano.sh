#!/usr/bin/env bash
# =============================================================================
# run_interleave_gemini_nanbanana.sh
#
# Full benchmark sweep using:
#   VLM       : Gemini 2.0 Flash (API)
#   Generator : Gemini image generation / nano-banana (API)
#
# Both are API-based — no GPU needed for this script.
# Run with plain `python` (not accelerate launch), single process.
#
# API key setup
# -------------
# VLM and generator can use the SAME or DIFFERENT Gemini project keys.
#
# Same key (most common):
#   export VLM_GEMINI_API_KEY=TO_BE_FILLED_GEMINI_VLM_KEY
#   export GEN_GEMINI_API_KEY=TO_BE_FILLED_GEMINI_GENERATION_KEY
#
# Different keys (e.g. separate GCP projects with different quotas):
#   export VLM_GEMINI_API_KEY=TO_BE_FILLED_GEMINI_VLM_KEY
#   export GEN_GEMINI_API_KEY=TO_BE_FILLED_GEMINI_GENERATION_KEY
#
# Or pass inline:
#   VLM_GEMINI_API_KEY=TO_BE_FILLED_GEMINI_VLM_KEY GEN_GEMINI_API_KEY=TO_BE_FILLED_GEMINI_GENERATION_KEY bash run_interleave_gemini_nanabana.sh
#
# Rate limits
# -----------
# Gemini 2.0 Flash free tier: ~15 RPM, paid tier: up to 2000 RPM.
# Adjust VLM_RPM, GEN_QPS, VLM_CONCURRENCY, GEN_CONCURRENCY accordingly.
# Default values below are conservative (safe for free tier).
# For paid tier: VLM_RPM=500 GEN_QPS=8 VLM_CONCURRENCY=32 GEN_CONCURRENCY=16
# =============================================================================
set -euo pipefail

# =============================================================================
# Config — edit these
# =============================================================================

SCRIPT="src/interleave_unified.py"
DATA_ROOT="${DATA_ROOT:-data/processed}"
OUT_ROOT="runs_new/interleave/gemini_flash_nanabana"

# VLM: Gemini 2.0 Flash
VLM_MODEL="gemini-2.0-flash"
VLM_PROVIDER="gemini"
VLM_CONCURRENCY=8          # concurrent Turn-1 + Turn-2 calls per process
VLM_RPM=60                 # requests per minute (token bucket)
VLM_RETRIES=4
MAX_TOKENS_PLAN=128        # planner output is short by design
MAX_TOKENS_FINAL=1024      # final answer — give enough room

# Generator: nano-banana (Gemini image gen)
GEN_MODEL="gemini-2.0-flash-preview-image-generation"
GEN_CONCURRENCY=4          # concurrent image gen calls
GEN_QPS=1.0                # requests per second (token bucket)
GEN_RETRIES=3

# Shared
TEMPERATURE=0.1
SEED=42
SEED_BASE=1234
MAX_IMAGES=10
BATCH_SIZE=16              # samples per flush_batch (purely CPU/RAM here, no GPU)
EXTRA_FLAGS="--resume --delete_shards"

# =============================================================================
# Dataset registry  "data_subpath:out_suffix"
# =============================================================================
declare -a DATASETS=(
    "ChartQAPro/test:chartqapro"
    "EmbSpatial/test:embspatial"
    "EMMA_CHEMISTRY/test:emma_chemistry"
    "EMMA_MATH/test:emma_math"
    "EMMA_PHYSICS/test:emma_physics"
    "EMMA_CODING/test:emma_coding"
    "ERQA/test:erqa"
    "MathVista/testmini:mathvista"
    "RealUnify/test:realunify"
    "RoboSpatial/configuration:robospatial_configuration"
    "RoboSpatial/compatibility:robospatial_compatibility"
    "RoboSpatial/context:robospatial_context"
    "Rover/test:rover"
    "SAT/SAT_test:sat"
    "VisualLogic/test:visuallogic"
    "VisualPuzzles/test:visualpuzzles"
    "VSTAR/test:vstar"
)

# =============================================================================
# Runner
# =============================================================================
run_one() {
    local data_subpath="$1"
    local out_suffix="$2"
    local out_dir="${OUT_ROOT}/${out_suffix}"
    local input_jsonl="${DATA_ROOT}/${data_subpath}/samples.jsonl"

    echo ""
    echo "================================================================="
    echo " dataset : ${data_subpath}"
    echo " out     : ${out_dir}"
    echo "================================================================="

    python "${SCRIPT}" \
        --vlm_backend       api \
        --vlm_provider      "${VLM_PROVIDER}" \
        --vlm_model         "${VLM_MODEL}" \
        --vlm_api_concurrency "${VLM_CONCURRENCY}" \
        --vlm_api_rpm       "${VLM_RPM}" \
        --vlm_api_retries   "${VLM_RETRIES}" \
        --gen_backend       api \
        --api_gen_model     "${GEN_MODEL}" \
        --api_gen_concurrency "${GEN_CONCURRENCY}" \
        --api_gen_qps       "${GEN_QPS}" \
        --api_gen_retries   "${GEN_RETRIES}" \
        --input_jsonl       "${input_jsonl}" \
        --out_dir           "${out_dir}" \
        --batch_size        "${BATCH_SIZE}" \
        --max_tokens_plan   "${MAX_TOKENS_PLAN}" \
        --max_tokens_final  "${MAX_TOKENS_FINAL}" \
        --temperature       "${TEMPERATURE}" \
        --max_images        "${MAX_IMAGES}" \
        --seed              "${SEED}" \
        --seed_base         "${SEED_BASE}" \
        ${EXTRA_FLAGS}
}

# =============================================================================
# Main
# =============================================================================

# Verify keys are set
if [[ -z "${VLM_GEMINI_API_KEY:-}" && -z "${GOOGLE_API_KEY:-}" ]]; then
    echo "ERROR: set VLM_GEMINI_API_KEY (or GOOGLE_API_KEY) for the VLM."
    exit 1
fi
if [[ -z "${GEN_GEMINI_API_KEY:-}" && -z "${GOOGLE_API_KEY:-}" ]]; then
    echo "ERROR: set GEN_GEMINI_API_KEY (or GOOGLE_API_KEY) for the generator."
    exit 1
fi

echo "VLM  : ${VLM_MODEL}  (provider=${VLM_PROVIDER}  concurrency=${VLM_CONCURRENCY}  rpm=${VLM_RPM})"
echo "GEN  : ${GEN_MODEL}  (concurrency=${GEN_CONCURRENCY}  qps=${GEN_QPS})"
echo "OUT  : ${OUT_ROOT}"
echo ""

for entry in "${DATASETS[@]}"; do
    IFS=":" read -r data_subpath out_suffix <<< "${entry}"
    run_one "${data_subpath}" "${out_suffix}"
done

echo ""
echo "All done. Results in: ${OUT_ROOT}"