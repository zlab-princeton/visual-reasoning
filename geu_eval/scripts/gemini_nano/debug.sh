#!/usr/bin/env bash
# =============================================================================
# debug_gemini_nanabana.sh
#
# Minimal smoke-test: 3 samples, one dataset, verbose output.
# Runs a single process (no accelerate), so errors are easy to read.
#
# Usage:
#   bash debug_gemini_nanabana.sh
#
# What to check after it finishes:
#   1. No Python traceback
#   2. outputs.all.jsonl has 3 records
#   3. Each record has a non-empty "pred"
#   4. At least some records have a non-null "output_image" → helper PNG saved
#   5. "error" field is null (or only "api_no_image" which is a soft skip)
# =============================================================================
set -euo pipefail

# ── API keys ─────────────────────────────────────────────────────────────────
export VLM_GEMINI_API_KEY="${VLM_GEMINI_API_KEY:?Set VLM_GEMINI_API_KEY}"
export GEN_GEMINI_API_KEY="${GEN_GEMINI_API_KEY:?Set GEN_GEMINI_API_KEY}"   # can be same as VLM key


python src/rerun_stage3.py \
    --input_jsonl  runs_new/interleave/gemini_flash_nanabana/chartqapro/outputs.all.jsonl \
    --out_jsonl    runs_new/interleave/gemini_flash_nanabana/chartqapro/outputs.stage3v2.jsonl \
    --limit 3
# ── config ───────────────────────────────────────────────────────────────────
SCRIPT="src/interleave_unified.py"
INPUT="${INPUT:-data/processed/VisualPuzzles/test/samples.jsonl}"
OUT="runs_new/debug/gemini_nanabana_$(date +%Y%m%d_%H%M%S)"
LIMIT=3

# =============================================================================
# Rate / concurrency parameters explained
# =============================================================================
#
# VLM (Gemini 2.0 Flash, text output):
#   --vlm_api_rpm N       Requests Per Minute allowed for VLM calls.
#                         Token bucket refills at N/60 tokens per second.
#                         Gemini 2.0 Flash limit: 2000 RPM (paid), 15 RPM (free).
#                         Each sample uses 2 VLM calls (Turn 1 + Turn 2),
#                         so effective throughput = RPM / 2 samples/min.
#
#   --vlm_api_concurrency N   Max simultaneous in-flight VLM requests.
#                             Within one flush_batch, up to N requests are sent
#                             concurrently via ThreadPoolExecutor.
#                             Rule of thumb: concurrency ≈ RPM / 60 * avg_latency_sec
#                             e.g. RPM=1800, latency≈2s → concurrency=60
#                             For debug: keep low (2-4) so errors are readable.
#
#   --vlm_api_retries N   Retry count on 429 / 5xx errors, exponential backoff.
#
# Generator (Nano Banana / Gemini imagen):
#   --api_gen_rpm N       Requests Per Minute for image generation calls.
#                         Same unit as --vlm_api_rpm. Internally converted to RPS.
#                         Nano Banana limit: 500 RPM.
#                         Each sample uses at most 1 gen call (only if hint non-empty).
#
#   --api_gen_concurrency N   Max simultaneous in-flight image gen requests.
#                             Image gen is slow (~3-10s per call), so higher
#                             concurrency helps throughput more than for VLM.
#                             Rule of thumb: concurrency ≈ QPS * avg_latency_sec
#                             e.g. QPS=8, latency≈5s → concurrency=40
#                             Capped by RPD (requests/day): 2000 RPD for nano banana.
#
#   --api_gen_retries N   Retry count. Note: retries consume RPD quota too.
#
# How token bucket works:
#   - Bucket starts full (capacity = concurrency slots)
#   - Each request consumes 1 token; tokens refill at rate=QPS or RPM/60
#   - If bucket empty, caller sleeps until next token available
#   - Prevents bursts that would trigger 429s
#
# For this debug run: conservative values, easy to read logs
VLM_RPM=60;           VLM_CONCURRENCY=2;  VLM_RETRIES=2
GEN_RPM=60;          GEN_CONCURRENCY=2;  GEN_RETRIES=2

# For full production runs (paid tier):
# VLM_RPM=1800;        VLM_CONCURRENCY=32; VLM_RETRIES=4
# GEN_RPM=500;         GEN_CONCURRENCY=8;  GEN_RETRIES=3
# =============================================================================

# ── run ──────────────────────────────────────────────────────────────────────
echo "=========================================="
echo " Debug run: Gemini 3.0 Flash + nano-banana"
echo " Input : ${INPUT}"
echo " Output: ${OUT}"
echo " Limit : ${LIMIT} samples"
echo " VLM   : rpm=${VLM_RPM} concurrency=${VLM_CONCURRENCY}"
echo " GEN   : rpm=${GEN_RPM} concurrency=${GEN_CONCURRENCY}"
echo "=========================================="
echo ""

python "${SCRIPT}" \
    --vlm_backend           api \
    --vlm_provider          gemini \
    --vlm_model             gemini-3-flash-preview \
    --vlm_api_concurrency   "${VLM_CONCURRENCY}" \
    --vlm_api_rpm           "${VLM_RPM}" \
    --vlm_api_retries       "${VLM_RETRIES}" \
    --gen_backend           api \
    --api_gen_model         gemini-2.5-flash-image \
    --api_gen_concurrency   "${GEN_CONCURRENCY}" \
    --api_gen_rpm           "${GEN_RPM}" \
    --api_gen_retries       "${GEN_RETRIES}" \
    --input_jsonl           "${INPUT}" \
    --out_dir               "${OUT}" \
    --batch_size            4 \
    --max_tokens_plan       2048 \
    --max_tokens_final      8192 \
    --temperature           0.1 \
    --max_images            10 \
    --seed                  42 \
    --seed_base             1234 \
    --limit                 "${LIMIT}" \
    --gemini_use_vertex      \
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
    print(f"  uid          : {r.get('uid','')}")
    print(f"  need_image   : {r.get('need_image')}")
    print(f"  gen_hint     : {(r.get('gen_hint') or '')[:80]!r}")
    print(f"  output_image : {r.get('output_image')}")
    print(f"  pred         : {(r.get('pred') or '')[:120]!r}")
    print(f"  error        : {r.get('error')}")
    print()

errors = [r for r in records if r.get('error') and r['error'] != 'api_no_image']
no_pred = [r for r in records if not r.get('pred')]
no_img  = [r for r in records if r.get('need_image') and not r.get('output_image')]

print("── Summary ─────────────────────────────────")
print(f"  Total                        : {len(records)}")
print(f"  Hard errors                  : {len(errors)}")
print(f"  Empty pred                   : {len(no_pred)}")
print(f"  hint set but no helper image : {len(no_img)}")

if errors:
    print("\n  Hard error details:")
    for r in errors:
        print(f"    uid={r['uid']}  error={r['error']}")

if len(errors) == 0 and len(no_pred) == 0:
    print("\n  ✓ All records look good!")
else:
    print("\n  ✗ Some records have issues — check above.")
PYEOF