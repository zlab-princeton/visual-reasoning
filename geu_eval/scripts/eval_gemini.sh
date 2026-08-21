#!/usr/bin/env bash
# =============================================================================
# run_judge_interleave.sh — LLM judge for all interleave datasets
#
# Smoke-test (5 records per dataset):
#   LIMIT=5 bash run_judge_interleave.sh
# Full run:
#   bash run_judge_interleave.sh
# =============================================================================
set -euo pipefail

export OPENAI_API_KEY="${OPENAI_API_KEY:?Set OPENAI_API_KEY}"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:?Set GOOGLE_API_KEY}"

SCRIPT="src/llm_judge_eval.py"
OUT_ROOT="runs_new/interleave/gemini_flash_nanabana"
LIMIT="${LIMIT:-0}"

run_judge() {
    local suffix="$1"
    local dir="${OUT_ROOT}/${suffix}"
    local input="${dir}/outputs.all.jsonl"

    if [ ! -f "${input}" ]; then
        echo "  SKIP: ${input} not found"
        return
    fi

    echo && echo "=== judge: ${suffix} ==="
    local limit_flag=""
    [ "${LIMIT}" -gt 0 ] && limit_flag="--limit ${LIMIT}"

    python "${SCRIPT}" \
        --provider    gemini \
        --model       gemini-2.5-flash-lite \
        --api_key     "${GOOGLE_API_KEY}" \
        --input_jsonl "${input}" \
        --out_jsonl   "${dir}/outputs.judged.jsonl" \
        --out_summary "${dir}/outputs.summary.json" \
        --max_concurrency 16 \
        --resume \
        --analyze_errors \
        ${limit_flag}
}

# G1
# run_judge "chartqapro"

# G2
# run_judge "visualpuzzles"
# run_judge "vstar"
# run_judge "robospatial_configuration"
# run_judge "sat"
# run_judge "emma_math"

# G3
# run_judge "mathvista"
run_judge "rover"
# run_judge "robospatial_context"
# run_judge "emma_chemistry"

# G4
# run_judge "visuallogic"
# run_judge "erqa"
# run_judge "robospatial_compatibility"
# run_judge "emma_coding"
# run_judge "emma_physics"

echo && echo "All done → ${OUT_ROOT}"