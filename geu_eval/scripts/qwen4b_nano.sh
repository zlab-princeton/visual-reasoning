# Make sure your Gemini key is available either via:
#   export GOOGLE_API_KEY=TO_BE_FILLED_GOOGLE_KEY
# or pass --nano_api_key
export GOOGLE_API_KEY="${GOOGLE_API_KEY:?Set GOOGLE_API_KEY}"
accelerate launch --num_processes 8 src/batched_interleave_nano.py \
  --vlm ${CKPT_ROOT:-ckpt}/Qwen3-VL-4B-Instruct \
  --chat_format qwen \
  --input_jsonl ${DATA_ROOT:-data/processed}/ChartQAPro/test/samples.jsonl \
  --out_dir runs/infer/interleave/qwen3vl4b_nanobanana \
  --batch_size 16 \
  --max_tokens_plan 512 \
  --max_tokens_final 1024 \
  --nano_model gemini-2.5-flash-image \
  --nano_concurrency 4 \
  --nano_qps 2 \
  --nano_retries 2 \
  --nano_api_key "$GOOGLE_API_KEY" \
  --resume --delete_shards
