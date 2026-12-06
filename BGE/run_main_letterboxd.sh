#!/bin/bash
# BGE model training script - Letterboxd dataset
# Run complete two-stage training pipeline

# Set GPU device
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Basic parameters
MODEL_PATH="../models/BGE-VL-MLLM-S2"
BASE_OUTPUT_DIR="./Letterboxd_train"
ENHANCED_OUTPUT_DIR="./Letterboxd_Enhanced_train"
IMAGE_DIR="../Letterboxd/posters_cleaned"
CSV_FILE="../Letterboxd/movies.csv"
BASE_DATA_PATH="./embeddings/Letterboxd"

python main.py \
    --model_path ${MODEL_PATH} \
    --stage1_base_dir ${BASE_OUTPUT_DIR} \
    --stage2_base_dir ${ENHANCED_OUTPUT_DIR} \
    --image_dir ${IMAGE_DIR} \
    --csv_file ${CSV_FILE} \
    --base_data_path ${BASE_DATA_PATH} \
    --stage1_num_rounds 3 \
    --stage2_num_rounds 2 \
    --batch_size 1 \
    --max_epochs 3 \
    --learning_rate 2e-5 \
    --temperature 0.07 \
    --precision bf16-mixed \
    --text_batch_size 8 \
    --image_batch_size 16 \
    --fused_batch_size 4
