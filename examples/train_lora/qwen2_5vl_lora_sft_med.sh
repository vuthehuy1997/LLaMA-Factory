#!/bin/bash

set -x

export CUDA_VISIBLE_DEVICES=2

# MODEL_PATH=/data/yuu/ai-data/yuu/llm/weights/Qwen/Qwen2.5-VL-3B-Instruct
MODEL_PATH=/data/yuu/ai-data/yuu/weights/Qwen/Qwen2.5-VL-3B-Instruct

llamafactory-cli train \
    --model_name_or_path ${MODEL_PATH} \
    --image_max_pixels 262144 \
    --trust_remote_code \
    --stage sft \
    --do_train \
    --finetuning_type lora \
    --lora_rank 16 \
    --lora_target all \
    --dataset mimic_cxr_text2text_train \
    --template qwen2_vl \
    --cutoff_len 2048 \
    --max_samples 100000 \
    --overwrite_cache \
    --preprocessing_num_workers 16 \
    --dataloader_num_workers 4 \
    --output_dir saves/qwen2_5vl-3b/lora/sft_med_text2text \
    --logging_steps 10 \
    --save_steps 100 \
    --plot_loss \
    --overwrite_output_dir \
    --save_only_model false \
    --report_to none \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-4 \
    --num_train_epochs 10.0 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --bf16 \
    --ddp_timeout 180000000 \
    # --do_eval \
    # --metric_for_best_model rougeL \
