export VLM_GEMINI_API_KEY="${VLM_GEMINI_API_KEY:?Set VLM_GEMINI_API_KEY}"
python src/rerun_stage3.py \
    --input_jsonl  runs_new/interleave/gemini_flash_nanabana/chartqapro/outputs.all.jsonl \
    --out_jsonl    runs_new/interleave/gemini_flash_nanabana/chartqapro/outputs.stage3v2.jsonl \
    --limit 3