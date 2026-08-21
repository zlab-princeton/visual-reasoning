# GEU evaluation code (latest_data)

This is the organized code portion of `Xyy0225/latest_data`. The source tree
was separated from large runtime products: generated images, predictions,
logs, failure cases, and result files are in the sibling `../artifacts/`
directory. The complete `geu_eval/UniCoT/` subtree was intentionally removed,
as requested.

## Layout

```text
code/
  requirements.txt       Pinned Python package versions (CUDA 12.8)
  environment.yml        Original Conda environment export
  README.md
  geu_eval/
    src/                  Inference, generation, judging, and evaluation
    preprocess/           Benchmark-to-JSONL conversion
    scripts/              Local, Gemini, GPT, and Slurm launchers
    fig/                  Plotting and figure-analysis scripts
    debug/                Small debugging utilities
    Bagel/                Bundled BAGEL model/training/evaluation source

artifacts/
  geu_eval/
    runs_new/             Runtime inputs, outputs, images, and JSONL shards
    failure_cases/        Sampled failure images and diagnostic metadata
    logs/                 Scheduler/stdout/stderr logs
    results/              Aggregated result summaries
    jsons/                Runtime/tool metadata
    inputs/               Explicit test input images
    embedded_results/     Bundled MME result files
    figures/              Rendered plots and plot data
    outputs/              Miscellaneous generated files
    cache/                Python bytecode cache

manifests/
  artifact_moves.csv
  reorganization_summary.json
```

The manifest records every move. Its `verified` field is `true`; retained
code, moved artifacts, and the intentional UniCoT removal account for all
14,918 source files and all source bytes.

## Workflows

Run commands from `code/geu_eval` on Linux unless a script says otherwise.

1. **Prepare data**

   `preprocess/process_to_jsonl.py` converts the benchmark inputs into the
   JSONL schema used by inference. `preprocess/preprocess_erqa.py` handles ERQA
   preprocessing and sharding. Existing dataset examples are in
   `scripts/process_data.sh`.

2. **Unified VLM inference**

   `src/text_unified.py` is the broad entry point. It supports local Hugging
   Face Qwen/GLM backends and API backends for OpenAI, Gemini, and Anthropic.
   It accepts `--backend`, `--model`, `--input_jsonl`, `--out_dir`, `--resume`,
   and retry/concurrency controls. The `scripts/gemini*`, `scripts/gpt*`, and
   `scripts/slurms/` files provide experiment presets.

3. **Interleaved planning, image generation, and final answers**

   - `src/interleave_unified.py`: staged VLM planning, optional helper-image
     generation, and final answering.
   - `src/interleave_unified_retry.py`: retry/resume-oriented variant.
   - `src/interleave_gpt.py`: GPT-oriented interleave flow.
   - `src/batched_interleave*.py`: Qwen/GLM implementations with SD3.5,
     FLUX, or Gemini image backends.

   `scripts/gemini_nano/` contains rate-limited Gemini/Nano Banana launchers.
   Slurm wrappers under `scripts/slurms/` set cluster resources and call those
   launchers.

4. **Image generation**

   `src/batched_generation.py` and `src/batched_generation_flux.py` consume a
   stage-one JSONL and generate SD3.5 or FLUX images. `scripts/sd_gen.sh`
   shows the multi-GPU `torchrun` invocation. `src/batched_gen_hint.py` creates
   generation hints before this stage.

5. **Evaluation, failure sampling, and targeted reruns**

   - `src/llm_judge.py`, `src/llm_judge_eval.py`, and `src/llm_judge_v2.py`
     judge JSONL predictions with configurable API concurrency and resume.
   - `src/evaluation/` contains deterministic benchmark evaluators, including
     ChartQAPro and ReUnify helpers.
   - `src/sample_failures.py` samples judged failures from a run and copies
     source/generated images plus diagnostic JSON/text into `failure_cases/`.
   - `src/rerun_stage3.py` reruns only the final answer turn from a prior
     interleave JSONL, with `--resume`, `--limit`, and API rate controls.

## Runtime paths

Dataset and checkpoint paths are portable. Shell launchers use relative
defaults and accept environment overrides; Python entry points use CLI
arguments or the same environment variables. The main path settings are:

- `DATA_ROOT`: processed inference datasets (default: `data/processed`)
- `RAW_DATA_ROOT`: raw benchmark datasets (default: `data/raw`)
- `PROCESSED_DATA_ROOT`: preprocessing output (default: `data/processed`)
- `RUNS_ROOT`: evaluation inputs and outputs (default: `runs`)
- `CKPT_ROOT`: local model checkpoints (default: `ckpt`)
- `QWEN25VL_MODEL`: local Qwen checkpoint or Hugging Face model ID

Run from `code/geu_eval`, for example:

```bash
DATA_ROOT=../../datasets/processed bash scripts/gemini/gemini_1.sh
python src/eval_vstar.py ../../artifacts/geu_eval/runs_new/vstar/outputs.all.jsonl
```

Use paths under `../../artifacts/geu_eval/` for generated results when
possible. Model checkpoints and external datasets are not included.

The repository is GPU-oriented. The pinned environment targets Python 3.11,
PyTorch 2.8 with CUDA 12.8, Transformers 5.0.0rc0, Diffusers 0.36,
Accelerate 1.12, and the listed API/vision packages. Install only the subset
needed by the selected backend; model checkpoints and external benchmark data
are not included here.

## API credentials

No secret value is retained in this tree. `geu_eval/.env.example` contains
only `TO_BE_FILLED_*` placeholders. Export the variables required by the
selected workflow before launch:

- OpenAI inference/judging: `OPENAI_API_KEY`
- Gemini generic clients: `GOOGLE_API_KEY` or `GEMINI_API_KEY`
- Split Gemini VLM/image generation: `VLM_GEMINI_API_KEY` and
  `GEN_GEMINI_API_KEY` (they may use the same key)
- Anthropic inference: `ANTHROPIC_API_KEY`
- Vertex AI: `GOOGLE_APPLICATION_CREDENTIALS`, `GOOGLE_CLOUD_PROJECT`,
  and optionally `GOOGLE_CLOUD_LOCATION` (default: `global`)
- Weights & Biases logging, if enabled: `WANDB_API_KEY`

Example for Bash:

```bash
export OPENAI_API_KEY=TO_BE_FILLED_OPENAI_KEY
export DATA_ROOT=../../datasets/processed
```

Replace every `TO_BE_FILLED_*` value before running. Do not commit a populated
`.env` file or print credentials in logs.

## BAGEL

`geu_eval/Bagel` is the bundled BAGEL implementation with its own README,
training/evaluation guides, requirements, model code, data loaders, Gradio app,
and benchmark tools. Its `test_images` and bundled MME `Your_Results` were
moved to artifacts; source assets, benchmark definitions, and documentation
remain under `Bagel/`.

## Removed component

`geu_eval/UniCoT` was removed in full (177 files, 263,399,913 bytes). This is
recorded as `removed_unicot` in
`manifests/reorganization_summary.json`, rather than treated as an accounting
loss.
# visual-reasoning
