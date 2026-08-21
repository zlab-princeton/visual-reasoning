#!/usr/bin/env bash
# =============================================================================
# debug_infer_text.sh
#
# Minimal smoke-test for infer_text.py: 3 samples, Gemini API backend.
# Single process, no accelerate — errors are easy to read.
#
# Usage:
#   bash debug_infer_text.sh
#
# What to check after it finishes:
#   1. No Python traceback
#   2. outputs.all.jsonl has 3 records
#   3. Each record has a non-empty "pred"
#   4. "error" field is null
# =============================================================================
set -euo pipefail

# ── API keys ─────────────────────────────────────────────────────────────────
export VLM_GEMINI_API_KEY="${VLM_GEMINI_API_KEY:?Set VLM_GEMINI_API_KEY}"

# ── config ───────────────────────────────────────────────────────────────────
SCRIPT="src/text_unified.py"
INPUT="${INPUT:-data/processed/VisualPuzzles/test/samples.jsonl}"
OUT="runs_new/debug/infer_text_$(date +%Y%m%d_%H%M%S)"
LIMIT=3

# =============================================================================
# Rate / concurrency parameters
# =============================================================================
#
# Unlike interleave (2 VLM calls + 1 gen call per sample), text inference uses
# exactly 1 VLM call per sample, so throughput = RPM samples/min directly.
#
#   --api_rpm N          Requests per minute. Token bucket refills at N/60/sec.
#                        Gemini 3 Flash limit: ~1000 RPM (paid).
#                        For debug: keep low (60) so logs are readable.
#
#   --api_concurrency N  Max simultaneous in-flight requests.
#                        Rule of thumb: concurrency ≈ RPM / 60 * avg_latency_sec
#                        e.g. RPM=600, latency≈2s → concurrency=20
#                        For debug: keep at 2.
#
# For full production runs:
# API_RPM=800; API_CONCURRENCY=16
# =============================================================================
API_RPM=60;  API_CONCURRENCY=2

# ── run ──────────────────────────────────────────────────────────────────────
echo "=========================================="
echo " Debug run: infer_text (Gemini, text-only)"
echo " Input : ${INPUT}"
echo " Output: ${OUT}"
echo " Limit : ${LIMIT} samples"
echo " RPM=${API_RPM}  concurrency=${API_CONCURRENCY}"
echo "=========================================="
echo ""

python "${SCRIPT}" \
    --backend           api \
    --provider          gemini \
    --model             gemini-3-flash-preview \
    --gemini_api_key    "${VLM_GEMINI_API_KEY}" \
    --api_rpm           "${API_RPM}" \
    --api_concurrency   "${API_CONCURRENCY}" \
    --input_jsonl       "${INPUT}" \
    --out_dir           "${OUT}" \
    --max_tokens        8192 \
    --temperature       0.1 \
    --max_images        10 \
    --seed              42 \
    --limit             "${LIMIT}" \
    --delete_shards

# ── inspect output ───────────────────────────────────────────────────────────
OUTFILE="${OUT}/outputs.all.jsonl"
echo ""
echo "=========================================="
echo " Results: ${OUTFILE}"
echo "=========================================="

if [ ! -f "${OUTFILE}" ]; then
    echo "ERROR: output file not found — inference likely crashed."
    exit 1
fi

N=$(wc -l < "${OUTFILE}")
echo " Records written: ${N}"
echo ""

python3 - "${OUTFILE}" << 'PYEOF'
import json, sys

path = sys.argv[1]
records = [json.loads(l) for l in open(path) if l.strip()]

for i, r in enumerate(records, 1):
    print(f"── Record {i} ──────────────────────────────")
    print(f"  uid     : {r.get('uid','')}")
    print(f"  pred    : {(r.get('pred') or '')[:120]!r}")
    print(f"  answer  : {(r.get('answer') or '')[:80]!r}")
    print(f"  error   : {r.get('error')}")
    print()

errors  = [r for r in records if r.get('error')]
no_pred = [r for r in records if not r.get('pred')]

print("── Summary ─────────────────────────────────")
print(f"  Total       : {len(records)}")
print(f"  Hard errors : {len(errors)}")
print(f"  Empty pred  : {len(no_pred)}")

if errors:
    print("\n  Error details:")
    for r in errors:
        print(f"    uid={r['uid']}  error={r['error']}")

if len(errors) == 0 and len(no_pred) == 0:
    print("\n  ✓ All records look good!")
else:
    print("\n  ✗ Some records have issues — check above.")
PYEOF