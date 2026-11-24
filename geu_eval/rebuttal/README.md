# Reproducing the additional experiments

| Experiment | Evaluation cohort | Outputs in the paper |
| --- | --- | --- |
| Janus-Pro-7B | 5,906 paired questions across ten tasks | [Table 3](../fig/tables/main_results_1.png) and [Table 4](../fig/tables/main_results_2.png) |
| Sequential FLUX edits with a fixed hint | ChartQAPro (1,425), ERQA (400), MathVista (1,000) | [Table 10](../fig/tables/extended_visual_scaling.png) |
| Matched helper-image controls | VSTAR (191), RoboSpatial-Compatibility (105), ChartQAPro (1,425) | [Table 11](../fig/tables/matched_helpers.png) |

## Recompute the results on CPU

From the repository root, run

```bash
python geu_eval/rebuttal/summarize.py --output results.json
```

The three compressed CSVs contain 44,804 final decisions. Each row identifies a benchmark, question UID, condition, and correctness bit. The command recomputes the Janus pairs, every evaluated scaling checkpoint, and the matched conditions. The matched report includes the crop-eligible subsets, correct-to-incorrect and incorrect-to-correct transitions, and paired 95% bootstrap intervals from 2,000 resamples. In the score files, `RoboSpatial` identifies Compatibility. The Configuration task has its own label. [Released scores](results)

## Prepare the data

The commands below run from `geu_eval/` on Linux. Use different Python environments for Janus and Qwen/FLUX. The first group of commands uses the Janus environment. The package versions below match the recorded runs. Select the PyTorch wheel for your CUDA installation.

```bash
cd geu_eval
export JANUS_RUN_ROOT="$PWD/runs/janus"
mkdir -p "$JANUS_RUN_ROOT"
git clone https://github.com/deepseek-ai/Janus.git "$JANUS_RUN_ROOT/Janus"
git -C "$JANUS_RUN_ROOT/Janus" checkout 1daa72fa409002d40931bd7b36a9280362469ead
python -m pip install -r rebuttal/janus/requirements.txt
python -m pip install --no-deps -e "$JANUS_RUN_ROOT/Janus"

python rebuttal/janus/prepare.py
python rebuttal/janus/download_remaining.py
python rebuttal/janus/prepare_remaining.py
```

Preparation downloads the recorded upstream revisions, writes local PNGs and JSONL files, and saves the Janus-Pro-7B checkpoint path. Pass `--data-only` to the first preparation command when running only Qwen/FLUX. For VSTAR, the adapter reads both question types in official order and resizes the longest side to 1,024 pixels using bicubic interpolation. An existing snapshot can be passed via `--vstar-raw`. ChartQAPro uses the 1,425 supported single-turn questions after the paragraph-context and conversational exclusions. The Rover-TG evaluation excludes the embodied subtype. ERQA keeps every original image for each question. [Dataset revisions](janus/dataset_revisions.json) · [VSTAR source](https://huggingface.co/datasets/craigwu/vstar_bench/tree/d9ae62c903da0c98336e85c5ee89cd863b04b4da)

## Run Janus-Pro-7B

The same model answers directly, plans one hint, generates one helper conditioned on the original image embeddings and that hint, and answers the question with both sources. Generation uses 576 image tokens for a 384 × 384 output, guidance 5, temperature 1, and a per-UID seed. Text decoding is greedy, with up to 2,048 new tokens. The VSTAR, RoboSpatial-Compatibility, and MathVista run used a 4,096-token context and batch size 4. The other seven tasks used a 16,384-token context and batch size 2. [Inference code and prompts](janus/run.py)

The released run sharded each cohort across eight ranks. This loop preserves the same grouping on a single GPU. On eight GPUs the ranks can run concurrently, with one visible GPU per rank.

```bash
for rank in 0 1 2 3 4 5 6 7; do
  python rebuttal/janus/run.py full --rank "$rank" --world 8 || exit 1
  python rebuttal/janus/run.py remaining --rank "$rank" --world 8 || exit 1
done
```

## Run scaling and matched controls

Switch to the Qwen/FLUX environment. The commands use local copies of Qwen3-VL-8B-Instruct and FLUX.1-Kontext-dev. The evaluated package versions and checkpoint revisions are included here. [Dependencies](engines/requirements.txt) · [Checkpoint revisions](scaling/model_manifest.json)

```bash
python -m pip install -r rebuttal/engines/requirements.txt
export VLM="$PWD/ckpt/Qwen3-VL-8B-Instruct"
export FLUX="$PWD/ckpt/FLUX.1-Kontext-dev"
hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --local-dir "$VLM"
hf download black-forest-labs/FLUX.1-Kontext-dev --revision 24e9dedc4ef646698dc8eb4e18ae2cec3c9fea0d --local-dir "$FLUX"

export SCALING="$PWD/runs/fixed_hint_scaling"
python rebuttal/prepare_runs.py scaling --work-dir "$SCALING" \
  --data-root "$JANUS_RUN_ROOT" --vlm "$VLM" --generator "$FLUX"
while IFS= read -r shard; do
  python rebuttal/scaling/run_scaling.py --config "$SCALING/config.json" --benchmark "$shard" || exit 1
done < "$SCALING/shards.txt"

export MATCHED="$PWD/runs/matched_helpers"
python rebuttal/prepare_runs.py matched --work-dir "$MATCHED" \
  --data-root "$JANUS_RUN_ROOT" --vlm "$VLM" --generator "$FLUX" --reuse-chart-from "$SCALING/runs"
while IFS= read -r shard; do
  python rebuttal/matched/run.py --config "$MATCHED/config.json" --shard "$shard" || exit 1
done < "$MATCHED/shards.txt"
```

Each listed shard runs independently on one GPU. For scaling, round 1 edits the first original image. Each later round edits the previous helper with the same hint and per-UID seed. The VLM sees the originals and only the current helper at answer time. All ten edits run. The answer checkpoints are 0, 1, 2, 3, 4, 5, 8, and 10. FLUX uses 24 denoising steps per call. Figure 5 reports the original one-to-two-call comparison. [Original Figure 5](../fig/fig5/scaling.pdf) · [Extended run settings](scaling/settings.json)

For the matched controls, the hint, conversation history, and final-answer instruction are shared within each comparison. Repeated-original supplies the first original again in the answer turn. For an explicit crop/zoom request, Qwen localizes a box from the first image and the hint. The code crops those original pixels and resizes the longest edge to 1,024 pixels with bicubic interpolation. The preservation condition adds an instruction to retain task-relevant evidence during hint planning. The published run reused the scaling run’s first ChartQAPro plan and helper. Omitting `--reuse-chart-from` generates those artifacts from scratch. [Prompts and crop implementation](matched/protocol.py)

## Score new predictions

Set `JUDGE_URL` to the full chat-completions URL and supply `JUDGE_API_KEY` in the environment. The default authentication header is `Authorization: Bearer …`. For a gateway with a custom header, set `JUDGE_AUTH_HEADER` to its name. The endpoint must serve `gemini-2.5-flash-lite`. [Judge prompt and settings](judge_config.json)

```bash
python rebuttal/janus/score_rules.py "$JANUS_RUN_ROOT"
python rebuttal/janus/judge.py "$JANUS_RUN_ROOT/scoring"
python rebuttal/janus/merge_scores.py "$JANUS_RUN_ROOT/scoring"

python rebuttal/scaling/prepare_scores.py --config "$SCALING/config.json" --out "$SCALING/judge_input"
python rebuttal/matched/score.py --input-root "$SCALING/judge_input" --out "$SCALING/scoring"
python rebuttal/matched/score.py --input-root "$MATCHED/runs" --out "$MATCHED/scoring"
```

Conservative rules resolve unambiguous answers. Flash-Lite scores the remaining responses at temperature 0 with a 256-token JSON budget. For malformed outputs, the matched and scaling scorer retries with a boolean-only format. The Janus scorer also supports targeted 1,024-token retries for truncated or malformed responses. The run records each fallback and leaves API failures unresolved. [Janus scoring counts by format and budget](results/janus_judge_counts.json)
