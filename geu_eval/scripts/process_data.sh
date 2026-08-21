#!/usr/bin/env bash
set -e

RAW_DATA_ROOT="${RAW_DATA_ROOT:-data/raw}"
PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-data/processed}"

# python preprocess/process_to_jsonl.py \
#   --benchmark ChartQAPro \
#   --dataset ${RAW_DATA_ROOT}/ChartQAPro/data \
#   --split test \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache

# python preprocess/process_to_jsonl.py \
#   --benchmark MathVista \
#   --dataset ${RAW_DATA_ROOT}/MathVista/data \
#   --split testmini \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache

# python preprocess/process_to_jsonl.py \
#   --benchmark VisualPuzzles \
#   --dataset ${RAW_DATA_ROOT}/VisualPuzzles/data \
#   --split test \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache


# python preprocess/process_to_jsonl.py \
#   --benchmark VisualLogic \
#   --dataset ${RAW_DATA_ROOT}/VisuLogic \
#   --split test \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache


# python preprocess/process_to_jsonl.py \
#   --benchmark EMMA_CHEMISTRY \
#   --dataset ${RAW_DATA_ROOT}/EMMA-mini/Chemistry \
#   --split test \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache

# python preprocess/process_to_jsonl.py \
#   --benchmark EMMA_MATH \
#   --dataset ${RAW_DATA_ROOT}/EMMA-mini/Math \
#   --split test \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache

# python preprocess/process_to_jsonl.py \
#   --benchmark EMMA_PHYSICS \
#   --dataset ${RAW_DATA_ROOT}/EMMA-mini/Physics \
#   --split test \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache

# python preprocess/process_to_jsonl.py \
#   --benchmark EMMA_CODING \
#   --dataset ${RAW_DATA_ROOT}/EMMA-mini/Coding \
#   --split test \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache


# python preprocess/process_to_jsonl.py \
#   --benchmark RoboSpatial \
#   --dataset ${RAW_DATA_ROOT}/RoboSpatial-Home/data \
#   --split configuration \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache


# python preprocess/process_to_jsonl.py \
#   --benchmark RoboSpatial \
#   --dataset ${RAW_DATA_ROOT}/RoboSpatial-Home/data \
#   --split context \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache


#   python preprocess/process_to_jsonl.py \
#   --benchmark RoboSpatial \
#   --dataset ${RAW_DATA_ROOT}/RoboSpatial-Home/data \
#   --split compatibility \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache



# python preprocess/process_to_jsonl.py \
#   --benchmark Rover \
#   --dataset ${RAW_DATA_ROOT}/ROVER/ROVER-TG \
#   --split test \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache


# python preprocess/process_to_jsonl.py \
#   --benchmark EmbSpatial \
#   --dataset ${RAW_DATA_ROOT}/EmbSpatial-Bench \
#   --split test \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache

# python preprocess/process_to_jsonl.py \
#   --benchmark VSTAR \
#   --dataset ${RAW_DATA_ROOT}/vstar_bench \
#   --split test \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache


#   python preprocess/process_to_jsonl.py \
#   --benchmark SAT \
#   --dataset ${RAW_DATA_ROOT}/SAT \
#   --split SAT_test \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache

#!/usr/bin/env bash
# set -euo pipefail

TFRECORD=${RAW_DATA_ROOT}/ERQA/data/erqa.tfrecord
OUT_ROOT=${PROCESSED_DATA_ROOT}
SPLIT=test

python preprocess/preprocess_erqa.py \
  --tfrecord "$TFRECORD" \
  --split "$SPLIT" \
  --out_root "$OUT_ROOT" \
  --num_shards 1 \
  --shard_index 0 \
  --max_image_side 0 \
  --image_format png \
  --max_images_per_sample 8


# python preprocess/process_to_jsonl.py \
#   --benchmark RealUnify \
#   --dataset ${RAW_DATA_ROOT}/RealUnify \
#   --split test \
#   --out_root ${PROCESSED_DATA_ROOT} \
#   --num_proc 32 \
#   --writer_batch_size 64 \
#   --max_image_side 0 \
#   --image_format png \
#   --max_images_per_sample 8 \
#   --disable_hf_cache


