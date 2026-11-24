# Can Image Generation Help Visual Reasoning? An Empirical Study

Research code and reproducible figures for a systematic study of image generation as an intermediate step in visual reasoning.

![Figure 1. A stool changes color in a generated helper. The accuracy plot and six image pairs show how generation can change visual evidence.](geu_eval/fig/fig1/teaser.png)

## Abstract

We test whether a generated helper improves the answer to a visual question. Across 13 modular VLM–generator pairs, generation lowers mean accuracy by 3.7 percentage points. Both unified models, BAGEL and Janus-Pro-7B, lose accuracy on eight of ten tasks. On VSTAR, adding a generated helper to the same planning hint lowers accuracy by 10.47 points. Across ten repeated edits, ChartQAPro and MathVista stay below their no-generation baselines, while ERQA gains three points.

## Additional experiments

| Experiment | Scope | Paper results |
| --- | --- | --- |
| Janus-Pro-7B | 5,906 paired questions, ten tasks | [Table 3](geu_eval/fig/tables/main_results_1.png) and [Table 4](geu_eval/fig/tables/main_results_2.png) |
| Fixed-hint scaling | Eight checkpoints from zero to ten edits on three tasks | [Table 10](geu_eval/fig/tables/extended_visual_scaling.png) |
| Matched helper controls | Hint only, repeated original, generated helper, eligible crops, and evidence-preserving hints on three tasks | [Table 11](geu_eval/fig/tables/matched_helpers.png) |

The released per-question scores reproduce the reported accuracies and paired error counts on CPU. The guide also gives commands for inference and semantic scoring. [Code, scores, and reproduction guide](geu_eval/rebuttal/README.md)

## Quick Start

### Reproduce the figures (CPU only)

```bash
git clone https://github.com/zlab-princeton/visual-reasoning.git
cd visual-reasoning
python3 -m venv /tmp/visual-reasoning-fig-env
source /tmp/visual-reasoning-fig-env/bin/activate
python -m pip install -r geu_eval/fig/requirements.txt
python geu_eval/fig/render.py all --out-dir /tmp/visual-reasoning-figures
```

Install **Arial**, **Times New Roman**, **Chrome/Chromium**, and **XeLaTeX** first. Chrome is used for HTML figures; XeLaTeX assembles the table and plot in Figure 3. Pass `--chrome /path/to/chrome` if the browser is not detected. Plot-only reproduction needs neither a GPU nor API credentials. See the [figure guide](geu_eval/fig/README.md) for individual figures, dependencies, and source-data details.

### Set up model evaluation (Linux / NVIDIA GPU)

Use a separate Python 3.11 environment for inference:

```bash
conda create -n visual-reasoning python=3.11 -y
conda activate visual-reasoning
python -m pip install -r requirements.txt
cd geu_eval
```

The pinned inference environment uses PyTorch 2.8 with CUDA 12.8. Choose GPU memory and process count to fit the selected VLM and generator; each interleaved worker loads both models. Download model checkpoints and benchmark datasets separately, accepting their respective licenses. The figure assets are illustrative examples, not the evaluation datasets.

## Reproducing the experiments

Run the commands in this section from `geu_eval/`. Paths supplied to `--input_jsonl` and model arguments can be changed without editing the code. The commands below give concrete entry points; reproducing the reported benchmark values additionally requires the paper's exact data splits, checkpoints, prompts, generation settings, and evaluator. API model behavior can change over time. Full GPU/API experiments are separate from the figure-rendering checks.

### 1. Prepare benchmark data

Download each benchmark from its original release. The adapters in [preprocess/process_to_jsonl.py](geu_eval/preprocess/process_to_jsonl.py) and [preprocess/preprocess_erqa.py](geu_eval/preprocess/preprocess_erqa.py) convert supported inputs to the inference schema. [scripts/process_data.sh](geu_eval/scripts/process_data.sh) lists dataset-specific examples. For a local ChartQAPro dataset:

```bash
export RAW_DATA_ROOT="$PWD/data/raw"
export DATA_ROOT="$PWD/data/processed"
python preprocess/process_to_jsonl.py \
  --benchmark ChartQAPro \
  --dataset "$RAW_DATA_ROOT/ChartQAPro/data" \
  --split test --out_root "$DATA_ROOT" \
  --num_proc 8 --max_image_side 0 --image_format png
```

This writes `data/processed/ChartQAPro/test/samples.jsonl` and its images. Each JSONL record has the following shape; use real local image paths and retain benchmark-specific options/metadata:

```json
{"uid":"example-001","benchmark":"ChartQAPro","split":"test","question":"What is the value shown?","answer":"42","source_images":["/absolute/path/to/chart.png"],"meta":{"question_type":"factoid"}}
```

The paper reports ChartQAPro, VisuLogic, VisualPuzzles, VSTAR, Rover-TG, MathVista, SAT, ERQA, and the compatibility/configuration subsets of RoboSpatial. Loader names and split directories follow the existing presets (for example, `VisualLogic`, `Rover`, `MathVista/testmini`, and `SAT/SAT_test`); preserve them when preparing inputs.

### 2. Run the baseline

“Text-only” in the paper still includes the original image(s); it excludes auxiliary **generated** images.

```bash
export DATA_ROOT="$PWD/data/processed"
export CKPT_ROOT="$PWD/ckpt"
accelerate launch --num_processes 1 src/batched_inference.py \
  --model "$CKPT_ROOT/Qwen3-VL-8B-Instruct" \
  --input_jsonl "$DATA_ROOT/ChartQAPro/test/samples.jsonl" \
  --out_dir runs/text_only/qwen3vl8b/chartqapro \
  --batch_size 1 --max_tokens 2048 --temperature 0.1 --top_p 1.0 \
  --resume --delete_shards
```

Increase process count and batch size for your hardware. Predictions are merged into `outputs.all.jsonl`. For GLM or API-backed models, [src/text_unified.py](geu_eval/src/text_unified.py) provides `--backend local|api` and provider-specific options.

### 3. Run generation-augmented reasoning

The pipeline plans a helper image, generates it, then answers using the visual context. For Qwen3-VL 8B + FLUX.1-Kontext:

```bash
accelerate launch --num_processes 1 src/batched_interleave.py \
  --vlm "$CKPT_ROOT/Qwen3-VL-8B-Instruct" \
  --gen_backend flux --gen_model "$CKPT_ROOT/FLUX.1-Kontext-dev" \
  --input_jsonl "$DATA_ROOT/ChartQAPro/test/samples.jsonl" \
  --out_dir runs/interleave/qwen3vl8b_flux/chartqapro \
  --batch_size 1 --dtype bf16 --max_images 10 \
  --max_tokens_plan 256 --max_tokens_final 1024 \
  --flux_use_t5 --flux_steps 24 --flux_guidance 2.5 --flux_true_cfg_scale 1.0 \
  --resume --delete_shards
```

Use [scripts/qwen8b_interleave.sh](geu_eval/scripts/qwen8b_interleave.sh) for the full benchmark list and SD3.5 settings. Other retained workflows include:

| Workflow | Entry points / presets |
|---|---|
| Qwen 4B and 8B | `scripts/qwen3_4b_text.sh`, `scripts/qwen3_text.sh`, `scripts/qwen4b_interleave.sh`, `scripts/qwen8b_interleave.sh` |
| Thinking ablations | `src/batched_inference_cot.py`, `scripts/qwen3_cot.sh` |
| GLM | `scripts/glm_text.sh`, `scripts/glm_interleave.sh`, `scripts/glm_interleave_flux.sh` |
| Gemini / Nano-Banana | `scripts/gemini/`, `scripts/gemini_nano/`, `src/interleave_unified.py` |
| GPT/API pipelines | `scripts/gpt/`, `src/text_unified.py`, `src/interleave_gpt.py` |
| Unified BAGEL model | [BAGEL documentation](geu_eval/Bagel/README.md), with its own environment and checkpoint requirements |

For API runs, export only the credentials needed by your chosen backend: `OPENAI_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `VLM_GEMINI_API_KEY` and `GEN_GEMINI_API_KEY`, or `ANTHROPIC_API_KEY`. See [the environment example](geu_eval/.env.example). Shell presets are experiment examples; inspect their model IDs, paths, process counts, and active dataset calls before launching a full sweep.

### 4. Evaluate predictions

The configurable judge writes per-example decisions and an aggregate summary. For example, with a Gemini judge:

```bash
export GOOGLE_API_KEY="your-api-key"
python src/llm_judge_eval.py \
  --provider gemini --model gemini-2.5-flash-lite \
  --input_jsonl runs/interleave/qwen3vl8b_flux/chartqapro/outputs.all.jsonl \
  --out_jsonl runs/interleave/qwen3vl8b_flux/chartqapro/outputs.judged.jsonl \
  --out_summary runs/interleave/qwen3vl8b_flux/chartqapro/summary.json \
  --max_concurrency 4 --resume
```

The original experiments used Gemini-2.5-Flash for semantic scoring. The Janus, matched-control, and extended scaling experiments used Gemini-2.5-Flash-Lite. Deterministic evaluators are also available under [src/evaluation/](geu_eval/src/evaluation/) and in `src/eval_vstar.py`; the ChartQAPro evaluator additionally requires `anls`.

## Benchmark results

Reported accuracies (%) from the manuscript are included as [structured source data](geu_eval/fig/data/benchmarks.json). They are not newly measured by the figure scripts. Across **13 modular VLM–generator pairs × 10 tasks**, the mean changes from **54.2% to 50.5%** (−3.7 percentage points); **106/130 comparisons** decline (82% rounded). Each generator is paired with its own VLM baseline; models with more generators contribute more pairs. BAGEL and Janus-Pro-7B appear in the separate unified-model rows.

The main tables below are reproduced directly from the paper. Click either image to view it at full resolution.

[![Paper Table 3: ChartQAPro, VisuLogic, VisualPuzzles, VSTAR, and Rover-TG.](geu_eval/fig/tables/main_results_1.png)](geu_eval/fig/tables/main_results_1.png)

[![Paper Table 4: MathVista, SAT, ERQA, RS-Compat., and RS-Config..](geu_eval/fig/tables/main_results_2.png)](geu_eval/fig/tables/main_results_2.png)

Small colored numbers show changes in percentage points relative to the matching baseline (green: increase; red: decrease). Bold values mark the best accuracy within each model group, including ties. RS-Compat. and RS-Config. denote RoboSpatial compatibility and configuration. Improvements are task-dependent; RoboSpatial compatibility is a notable exception to the dominant degradation pattern.

## Repository layout

```text
geu_eval/
  src/          Inference, generation, judging, and evaluation
  preprocess/   Benchmark adapters
  scripts/      Experiment presets and cluster launchers
  fig/          Current Figures 1–5, result tables, source data, and rendering scripts
  rebuttal/     Janus, sequential scaling, matched controls, and paired question-level scores
  Bagel/        Bundled BAGEL implementation and documentation
```

Model checkpoints, complete datasets, generated experiment outputs, and cluster logs are not included. The figure folder includes source assets and the published previews. Figure renders default to the ignored `.build/` directory.

## Citing

<!-- Add the BibTeX entry here when available. -->
