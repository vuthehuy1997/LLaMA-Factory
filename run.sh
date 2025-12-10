#!/bin/bash
export CUDA_VISIBLE_DEVICES=${GPU_ID:-1}
export GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.8}
export LOG_LEVEL=${LOG_LEVEL:-info}
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
export MAX_NUM_SEQS=${MAX_NUM_SEQS-32}

export MODEL_PATH="./output/qwen2_5vl-3b_lora_sft"
export SERVED_MODEL_NAME="qwen2_5vl-3b_lora_sft"

# export MODEL_PATH="/data/yuu/ai-data/yuu/weights/Qwen/Qwen2.5-VL-3B-Instruct"

python3 -m vllm.entrypoints.openai.api_server \
    --model $MODEL_PATH \
    --host 0.0.0.0 \
    --port 8001 \
    --served-model-name $SERVED_MODEL_NAME \
    --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \
    --uvicorn-log-level $LOG_LEVEL \
    --disable-log-stats \
    --disable-log-requests \
    --dtype float16

