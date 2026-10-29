# Visual Reasoning Meets Image Generation: How Far Does It Go?

Research code and reproducible figures for a systematic study of image generation as an intermediate step in visual reasoning.

![Teaser: a VLM prompts an image generator, then reasons over the generated image; accuracy decreases on average.](geu_eval/fig/fig1/teaser.png)

## Abstract

Language models *think in words*; then multimodal models might *think in images*. So we build a pipeline: when a model receives a visual question, it prompts an image generator and uses the output as additional context to answer. Yet, for both vision-language and unified models, we find that reasoning with image generation generally reduces accuracy. Compared with reasoning in text, mean accuracy drops 3.7 points, with declines in 82% of evaluations. We identify two limitations: (1) poor generation prompts and inaccurate generated images drive most failures; and (2) additional image generation yields smaller gains than additional textual reasoning. Overall, adding visual generation expands what models can produce, but for today it does not automatically make them better reasoners.

## News

<!-- Add dated announcements here. -->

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

This is an example judge invocation, not a claim that all table entries use this judge. Match the evaluation protocol for the experiment being reproduced. Deterministic evaluators are also available under [src/evaluation/](geu_eval/src/evaluation/) and in `src/eval_vstar.py`; the ChartQAPro evaluator additionally requires `anls`.

## Benchmark results

Reported accuracies (%) from the manuscript are included as [structured source data](geu_eval/fig/data/benchmarks.json). They are not newly measured by the figure scripts. Across **13 modular VLM–generator pairs × 10 tasks**, the mean changes from **54.2% to 50.5%** (−3.7 percentage points); **106/130 comparisons** decline (82% rounded). Each generator is paired with its own VLM baseline; models with more generators contribute more pairs. BAGEL is shown below but excluded from this modular aggregate.

<details>
<summary>Full results: ChartQAPro, VisuLogic, VisualPuzzles, VSTAR, Rover-TG</summary>

| Model / generator | ChartQAPro | VisuLogic | VisualPuzzles | VSTAR | Rover-TG |
|---|---:|---:|---:|---:|---:|
| **Gemini — baseline** | 66.4 | 36.4 | 46.2 | 88.0 | 41.9 |
| Gemini + Nano-Banana | 58.1 (-8.3) | 34.1 (-2.3) | 34.9 (-11.3) | 71.7 (-16.3) | 22.1 (-19.8) |
| **Qwen3-VL 4B — baseline** | 35.6 | 26.3 | 22.1 | 81.3 | 31.9 |
| Qwen3-VL 4B + SD3.5 | 33.6 (-2.0) | 25.4 (-0.9) | 23.3 (+1.2) | 63.4 (-17.9) | 18.3 (-13.6) |
| Qwen3-VL 4B + FLUX.1 | 35.5 (-0.1) | 26.0 (-0.3) | 22.7 (+0.6) | 77.5 (-3.8) | 18.3 (-13.6) |
| Qwen3-VL 4B + Qwen-Image-Edit | 33.2 (-2.4) | 24.7 (-1.6) | 21.9 (-0.2) | 50.8 (-30.5) | 16.0 (-15.9) |
| Qwen3-VL 4B + Nano-Banana | 35.2 (-0.4) | 24.9 (-1.4) | 23.4 (+1.3) | 59.7 (-21.6) | 21.5 (-10.4) |
| **Qwen3-VL 8B — baseline** | 40.8 | 25.6 | 23.1 | 81.6 | 22.9 |
| Qwen3-VL 8B + SD3.5 | 38.6 (-2.2) | 24.4 (-1.2) | 23.4 (+0.3) | 54.5 (-27.1) | 17.4 (-5.5) |
| Qwen3-VL 8B + FLUX.1 | 38.7 (-2.1) | 25.1 (-0.5) | 22.4 (-0.7) | 69.6 (-12.0) | 18.9 (-4.0) |
| Qwen3-VL 8B + Qwen-Image-Edit | 38.3 (-2.5) | 25.4 (-0.2) | 23.4 (+0.3) | 50.8 (-30.8) | 22.1 (-0.8) |
| Qwen3-VL 8B + Nano-Banana | 40.4 (-0.4) | 26.4 (+0.8) | 25.0 (+1.9) | 58.3 (-23.3) | 24.1 (+1.2) |
| **GLM-4.6V Flash — baseline** | 60.5 | 25.9 | 37.0 | 86.2 | 33.4 |
| GLM-4.6V Flash + SD3.5 | 56.9 (-3.6) | 24.8 (-1.1) | 34.9 (-2.1) | 60.7 (-25.5) | 28.8 (-4.6) |
| GLM-4.6V Flash + FLUX.1 | 58.9 (-1.6) | 25.1 (-0.8) | 34.2 (-2.8) | 82.2 (-4.0) | 29.1 (-4.3) |
| GLM-4.6V Flash + Qwen-Image-Edit | 56.7 (-3.8) | 25.0 (-0.9) | 33.9 (-3.1) | 54.9 (-31.3) | 32.1 (-1.3) |
| GLM-4.6V Flash + Nano-Banana | 58.9 (-1.6) | 25.4 (-0.5) | 35.1 (-1.9) | 57.9 (-28.3) | 32.5 (-0.9) |
| **BAGEL — baseline** | 29.4 | 41.3 | 26.2 | 67.0 | 25.6 |
| BAGEL + Generation | 26.0 (-3.4) | 39.3 (-2.0) | 25.2 (-1.0) | 47.6 (-19.4) | 20.6 (-5.0) |

</details>

<details>
<summary>Full results: MathVista, SAT, ERQA, RS-Compat., RS-Config.</summary>

| Model / generator | MathVista | SAT | ERQA | RS-Compat. | RS-Config. |
|---|---:|---:|---:|---:|---:|
| **Gemini — baseline** | 78.6 | 79.3 | 66.8 | 76.2 | 82.9 |
| Gemini + Nano-Banana | 74.5 (-4.1) | 76.7 (-2.6) | 64.3 (-2.5) | 76.2 (+0.0) | 81.0 (-1.9) |
| **Qwen3-VL 4B — baseline** | 62.3 | 66.3 | 44.3 | 45.7 | 80.8 |
| Qwen3-VL 4B + SD3.5 | 53.3 (-9.0) | 64.7 (-1.6) | 41.8 (-2.5) | 68.6 (+22.9) | 67.5 (-13.3) |
| Qwen3-VL 4B + FLUX.1 | 58.3 (-4.0) | 65.3 (-1.0) | 43.5 (-0.8) | 65.7 (+20.0) | 68.3 (-12.5) |
| Qwen3-VL 4B + Qwen-Image-Edit | 48.8 (-13.5) | 60.0 (-6.3) | 38.5 (-5.8) | 69.5 (+23.8) | 75.6 (-5.2) |
| Qwen3-VL 4B + Nano-Banana | 57.6 (-4.7) | 61.4 (-4.9) | 40.0 (-4.3) | 69.5 (+23.8) | 75.8 (-5.0) |
| **Qwen3-VL 8B — baseline** | 61.2 | 70.1 | 44.3 | 61.6 | 80.4 |
| Qwen3-VL 8B + SD3.5 | 52.4 (-8.8) | 64.3 (-5.8) | 40.0 (-4.3) | 77.1 (+15.5) | 77.2 (-3.2) |
| Qwen3-VL 8B + FLUX.1 | 57.3 (-3.9) | 65.4 (-4.7) | 42.8 (-1.5) | 70.5 (+8.9) | 81.3 (+0.9) |
| Qwen3-VL 8B + Qwen-Image-Edit | 56.9 (-4.3) | 61.6 (-8.5) | 38.5 (-5.8) | 77.1 (+15.5) | 75.6 (-4.8) |
| Qwen3-VL 8B + Nano-Banana | 60.7 (-0.5) | 61.8 (-8.3) | 40.0 (-4.3) | 72.4 (+10.8) | 79.4 (-1.0) |
| **GLM-4.6V Flash — baseline** | 83.3 | 65.8 | 47.8 | 66.7 | 79.8 |
| GLM-4.6V Flash + SD3.5 | 79.9 (-3.4) | 65.3 (-0.5) | 37.3 (-10.5) | 79.1 (+12.4) | 76.4 (-3.4) |
| GLM-4.6V Flash + FLUX.1 | 80.1 (-3.2) | 64.0 (-1.8) | 43.0 (-4.8) | 78.1 (+11.4) | 79.7 (-0.1) |
| GLM-4.6V Flash + Qwen-Image-Edit | 77.0 (-6.3) | 68.0 (+2.2) | 43.0 (-4.8) | 67.6 (+0.9) | 78.8 (-1.0) |
| GLM-4.6V Flash + Nano-Banana | 80.1 (-3.2) | 68.0 (+2.2) | 43.2 (-4.6) | 71.4 (+4.7) | 76.4 (-3.4) |
| **BAGEL — baseline** | 41.8 | 63.3 | 43.2 | 46.7 | 82.1 |
| BAGEL + Generation | 49.9 (+8.1) | 54.7 (-8.6) | 40.8 (-2.4) | 72.4 (+25.7) | 73.2 (-8.9) |

</details>

Parenthesized values are changes in percentage points relative to the matching baseline. RS-Compat. and RS-Config. denote RoboSpatial compatibility and configuration. Improvements are task-dependent; RoboSpatial compatibility is a notable exception to the dominant degradation pattern.

## Repository layout

```text
geu_eval/
  src/          Inference, generation, judging, and evaluation
  preprocess/   Benchmark adapters
  scripts/      Experiment presets and cluster launchers
  fig/          Current Figures 1–5, source data, and a portable rendering entry point
  Bagel/        Bundled BAGEL implementation and documentation
```

Model checkpoints, complete datasets, generated experiment outputs, and cluster logs are not included. The figure folder contains only the assets needed to redraw the paper figures and the teaser used above; generated render output defaults to an ignored `.build/` directory.

## Citing

<!-- Add the BibTeX entry here when available. -->
