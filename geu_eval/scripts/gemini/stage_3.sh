#!/usr/bin/env bash
# =============================================================================
# run_stage3_all.sh  —  Re-run Stage 3 (final answer) for ALL datasets
#
# Reads from existing interleave outputs.all.jsonl, rewrites Turn-2 prompt
# with gen_hint context, calls Gemini VLM API, writes outputs.stage3v2.jsonl.
#
# Model: gemini-2.5-flash-lite  (stable alias)
#
# Smoke-test (3 samples per dataset):
#   LIMIT=3 bash run_stage3_all.sh
# Full run:
#   bash run_stage3_all.sh
# =============================================================================
set -euo pipefail

export VLM_GEMINI_API_KEY="${VLM_GEMINI_API_KEY:?Set VLM_GEMINI_API_KEY}"

VLM_MODEL="gemini-3-flash-preview"
VLM_RPM=1500
VLM_CONCURRENCY=32
VLM_RETRIES=4

SCRIPT="src/rerun_stage3.py"
IN_ROOT="runs_new/interleave/gemini_flash_nanabana"
LIMIT="${LIMIT:-0}"

run_one() {
    local suffix="$1"
    local in_jsonl="${IN_ROOT}/${suffix}/outputs.all.jsonl"
    local out_jsonl="${IN_ROOT}/${suffix}/outputs.stage3v2.jsonl"

    echo && echo "=== ${suffix} ==="

    # Skip if output already fully exists (non-empty file)
    if [ -s "${out_jsonl}" ]; then
        echo "  [skip] ${out_jsonl} already exists and is non-empty"
        return 0
    fi

    if [ ! -f "${in_jsonl}" ]; then
        echo "  [skip] input not found: ${in_jsonl}"
        return 0
    fi

    local limit_flag=""
    [ "${LIMIT}" -gt 0 ] && limit_flag="--limit ${LIMIT}"

    python "${SCRIPT}" \
        --input_jsonl  "${in_jsonl}" \
        --out_jsonl    "${out_jsonl}" \
        --vlm_model    "${VLM_MODEL}" \
        --vlm_api_key  "${VLM_GEMINI_API_KEY}" \
        --vlm_rpm      "${VLM_RPM}" \
        --vlm_concurrency "${VLM_CONCURRENCY}" \
        --vlm_retries  "${VLM_RETRIES}" \
        --max_tokens   8192 \
        --temperature  0.1 \
        --batch_size   32 \
        --resume \
        ${limit_flag}
}

run_one "chartqapro"
# run_one "visuallogic"
run_one "erqa"
run_one "visualpuzzles"
run_one "vstar"
run_one "robospatial_configuration"
# run_one "sat"
run_one "emma_math"
run_one "mathvista"
run_one "rover"
# run_one "robospatial_context"
run_one "emma_chemistry"
run_one "emma_coding"
run_one "robospatial_compatibility"
run_one "emma_physics"
# run_one "embspatial"
# run_one "realunify"

echo && echo "All done → ${IN_ROOT}"
