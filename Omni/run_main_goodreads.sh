#!/bin/bash
# Omni模型训练脚本
# 支持多种运行模式：train, test, round_train, enhanced_round_train, full_pipeline

# 设置GPU设备
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# 基础参数
MODEL_PATH="./models/Qwen2.5-OmniEmbed-v0.1"
BASE_OUTPUT_DIR="./Steam_train"
ENHANCED_OUTPUT_DIR="./Steam_Enhanced_train"
IMAGE_DIR="./Steam/cleaned_images_resized"
CSV_FILE="./Steam/cleaned_games_data/detailed_description.csv"
BASE_DATA_PATH="./embeddings/Steam"

# 运行模式: train, test, round_train, enhanced_round_train, full_pipeline
MODE="full_pipeline"

python main.py \
    --mode ${MODE} \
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
    --text_batch_size 2 \
    --image_batch_size 4 \
    --fused_batch_size 1
