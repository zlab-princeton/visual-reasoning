export GOOGLE_API_KEY="${GOOGLE_API_KEY:?Set GOOGLE_API_KEY}"
python src/llm_judge_v2.py \
  --input_jsonl ${RUNS_ROOT:-runs}/infer/text_only/glm46v_rover/outputs.all.jsonl \
  --out_jsonl ${RUNS_ROOT:-runs}/rover/glm46v_judge.jsonl \
  --out_summary ${RUNS_ROOT:-runs}/rover/glm46v_judge_summary.json \
  --model gemini-2.0-flash \
  --api_key "$GOOGLE_API_KEY" \
  --max_concurrency 25
  # --root_dir ${RUNS_ROOT:-runs}/infer/cot \
#qwenvl 4b
python src/llm_judge_v2.py \
  --input_jsonl ${RUNS_ROOT:-runs}/infer/text_only/qwen3vl_4b_rover/outputs.all.jsonl \
  --out_jsonl ${RUNS_ROOT:-runs}/rover/qwen3vl_4b_judge.jsonl \
  --out_summary ${RUNS_ROOT:-runs}/rover/qwen3vl_4b_judge_summary.json \
  --model gemini-2.0-flash \
  --api_key "$GOOGLE_API_KEY" \
  --max_concurrency 25

#qwenvl 8b
python src/llm_judge_v2.py \
  --input_jsonl ${RUNS_ROOT:-runs}/infer/text_only/qwen3vl_8b_rover/outputs.all.jsonl \
  --out_jsonl ${RUNS_ROOT:-runs}/rover/qwen3vl_8b_judge.jsonl \
  --out_summary ${RUNS_ROOT:-runs}/rover/qwen3vl_8b_judge_summary.json \
  --model gemini-2.0-flash \
  --api_key "$GOOGLE_API_KEY" \
  --max_concurrency 25

#
python src/llm_judge_v2.py \
  --input_jsonl ${RUNS_ROOT:-runs}/infer/interleave_v2/glm46v_flux_firstimg/rover/outputs.all.jsonl \
  --out_jsonl ${RUNS_ROOT:-runs}/rover/glm46v_flux_judge.jsonl \
  --out_summary ${RUNS_ROOT:-runs}/rover/glm46v_flux_judge_summary.json \
  --model gemini-2.0-flash \
  --api_key "$GOOGLE_API_KEY" \
  --max_concurrency 25


python src/llm_judge_v2.py \
  --input_jsonl ${RUNS_ROOT:-runs}/infer/interleave_v2/glm46v_sd35_firstimg/rover/outputs.all.jsonl \
  --out_jsonl ${RUNS_ROOT:-runs}/rover/glm46v_sd35_judge.jsonl \
  --out_summary ${RUNS_ROOT:-runs}/rover/glm46v_sd35_judge_summary.json \
  --model gemini-2.0-flash \
  --api_key "$GOOGLE_API_KEY" \
  --max_concurrency 25


python src/llm_judge_v2.py \
  --input_jsonl ${RUNS_ROOT:-runs}/infer/interleave_v2/qwen3vl4b_flux_firstimg/rover/outputs.all.jsonl \
  --out_jsonl ${RUNS_ROOT:-runs}/rover/qwen3vl4b_flux_judge.jsonl \
  --out_summary ${RUNS_ROOT:-runs}/rover/qwen3vl4b_flux_judge_summary.json \
  --model gemini-2.0-flash \
  --api_key "$GOOGLE_API_KEY" \
  --max_concurrency 25


python src/llm_judge_v2.py \
  --input_jsonl ${RUNS_ROOT:-runs}/infer/interleave_v2/qwen3vl4b_sd35_firstimg/rover/outputs.all.jsonl \
  --out_jsonl ${RUNS_ROOT:-runs}/rover/qwen3vl4b_sd35_judge.jsonl \
  --out_summary ${RUNS_ROOT:-runs}/rover/qwen3vl4b_sd35_judge_summary.json \
  --model gemini-2.0-flash \
  --api_key "$GOOGLE_API_KEY" \
  --max_concurrency 25


python src/llm_judge_v2.py \
  --input_jsonl ${RUNS_ROOT:-runs}/infer/interleave_v2/qwen3vl8b_flux_firstimg/rover/outputs.all.jsonl \
  --out_jsonl ${RUNS_ROOT:-runs}/rover/qwen3vl8b_flux_judge.jsonl \
  --out_summary ${RUNS_ROOT:-runs}/rover/qwen3vl8b_flux_judge_summary.json \
  --model gemini-2.0-flash \
  --api_key "$GOOGLE_API_KEY" \
  --max_concurrency 25


python src/llm_judge_v2.py \
  --input_jsonl ${RUNS_ROOT:-runs}/infer/interleave_v2/qwen3vl8b_sd35_firstimg/rover/outputs.all.jsonl \
  --out_jsonl ${RUNS_ROOT:-runs}/rover/qwen3vl8b_sd35_judge.jsonl \
  --out_summary ${RUNS_ROOT:-runs}/rover/qwen3vl8b_sd35_judge_summary.json \
  --model gemini-2.0-flash \
  --api_key "$GOOGLE_API_KEY" \
  --max_concurrency 25