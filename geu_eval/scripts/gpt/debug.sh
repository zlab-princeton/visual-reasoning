#!/usr/bin/env bash
# =============================================================================
# debug_openai.sh
#
# Smoke-test: 3 samples, Gemini/GPT VLM + gpt-image-1-mini generator
#
# Usage:
#   bash debug_openai.sh
#
# What to check:
#   1. No traceback
#   2. outputs.all.jsonl has 3 records
#   3. Each record has non-empty "pred"
#   4. Some records have non-null "output_image"
#   5. "error" is null
# =============================================================================
set -euo pipefail

# ── API keys ──────────────────────────────────────────────────────────────────
export OPENAI_API_KEY="${OPENAI_API_KEY:?Set OPENAI_API_KEY}"

# VLM: use gpt-5-mini (cheapest capable model)
# Or switch to gemini if you want to save OpenAI credits for image gen only:
#   export VLM_GEMINI_API_KEY="TO_BE_FILLED_GEMINI_VLM_KEY"
#   change --vlm_backend api --vlm_provider gemini --vlm_model gemini-3-flash-preview

# ── config ────────────────────────────────────────────────────────────────────
SCRIPT="src/interleave_gpt.py"
INPUT="${INPUT:-data/processed/ChartQAPro/test/samples.jsonl}"
OUT="runs_new/debug/openai_$(date +%Y%m%d_%H%M%S)"
LIMIT=3

# Rate limits (conservative for debug)
VLM_RPM=60;   VLM_CONCURRENCY=2;   VLM_RETRIES=2
# gpt-image-1-mini: no strict RPM published, start conservative
IMG_RPM=30;   IMG_CONCURRENCY=2;   IMG_RETRIES=2

echo "=========================================="
echo " Debug: gpt-5-mini VLM + gpt-image-1-mini"
echo " Input : ${INPUT}"
echo " Output: ${OUT}"
echo " Limit : ${LIMIT} samples"
echo "=========================================="
echo ""

PYTHONUNBUFFERED=1 python "${SCRIPT}" \
    --vlm_backend           api \
    --vlm_provider          openai \
    --vlm_model             gpt-5-mini \
    --vlm_api_concurrency   "${VLM_CONCURRENCY}" \
    --vlm_api_rpm           "${VLM_RPM}" \
    --vlm_api_retries       "${VLM_RETRIES}" \
    --gen_backend           openai_image \
    --gen_model             gpt-image-1-mini \
    --openai_image_quality  low \
    --openai_image_size     1024x1024 \
    --openai_image_concurrency "${IMG_CONCURRENCY}" \
    --openai_image_rpm      "${IMG_RPM}" \
    --openai_image_retries  "${IMG_RETRIES}" \
    --input_jsonl           "${INPUT}" \
    --out_dir               "${OUT}" \
    --batch_size            4 \
    --max_tokens_plan       512 \
    --max_tokens_final      1024 \
    --temperature           0.1 \
    --max_images            10 \
    --seed                  42 \
    --seed_base             1234 \
    --limit                 "${LIMIT}" \
    --delete_shards

# ── inspect ───────────────────────────────────────────────────────────────────
OUTFILE="${OUT}/outputs.all.jsonl"
echo ""
echo "=========================================="
echo " Results: ${OUTFILE}"
echo "=========================================="

if [ ! -f "${OUTFILE}" ]; then
    echo "ERROR: output file not found"
    exit 1
fi

echo " Records: $(wc -l < "${OUTFILE}")"
echo ""

python3 - "${OUTFILE}" << 'PYEOF'
import json, sys
records = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
for i, r in enumerate(records, 1):
    print(f"── Record {i} ──────────────────────────")
    print(f"  uid          : {r.get('uid','')}")
    print(f"  need_image   : {r.get('need_image')}")
    print(f"  gen_hint     : {(r.get('gen_hint') or '')[:80]!r}")
    print(f"  output_image : {r.get('output_image')}")
    print(f"  pred         : {(r.get('pred') or '')[:120]!r}")
    print(f"  error        : {r.get('error')}")
    print()

errors  = [r for r in records if r.get('error')]
no_pred = [r for r in records if not r.get('pred')]
print(f"── Summary ──────────────────────────────")
print(f"  Total       : {len(records)}")
print(f"  Hard errors : {len(errors)}")
print(f"  Empty pred  : {len(no_pred)}")
if errors:
    for r in errors:
        print(f"    {r['uid']}: {r['error'][:100]}")
if not errors and not no_pred:
    print("\n  ✓ All good!")
else:
    print("\n  ✗ Check errors above")
PYEOF