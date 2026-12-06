#!/bin/bash
# GME模型评估脚本
# 支持基础模型评估和LoRA微调模型评估

# 设置GPU设备
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# 基础参数
MODEL_PATH="../models/gme-Qwen2-VL-7B-Instruct"
# LORA_PATH="./Steam_train/models/round_3/lora_weights"  # 取消注释以使用LoRA权重
EMBEDDINGS_DIR="./embeddings/Steam"
QUERY_FILE="../Steam/test_dataset_hybrid.json"
CROSS_MODAL_TEST_FILE="../Steam/test_dataset.json"
OUTPUT_FILE="./evaluate/gme_evaluation_results.json"

# 基础模型评估
python evaluate_model_emb_hybrid_gme.py \
    --model_path ${MODEL_PATH} \
    --embeddings_dir ${EMBEDDINGS_DIR} \
    --query_file ${QUERY_FILE} \
    --cross_modal_test_file ${CROSS_MODAL_TEST_FILE} \
    --output_file ${OUTPUT_FILE} \
    --batch_size 8

# 如果需要评估LoRA微调模型，取消下面的注释
# python evaluate_model_emb_hybrid_gme.py \
#     --model_path ${MODEL_PATH} \
#     --lora_path ${LORA_PATH} \
#     --embeddings_dir ${EMBEDDINGS_DIR} \
#     --query_file ${QUERY_FILE} \
#     --cross_modal_test_file ${CROSS_MODAL_TEST_FILE} \
#     --output_file "./evaluate/gme_evaluation_results_lora.json" \
#     --batch_size 8
