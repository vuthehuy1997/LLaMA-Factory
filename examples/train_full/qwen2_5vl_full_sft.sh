#!/bin/bash

set -x

export CUDA_VISIBLE_DEVICES=1
export FORCE_TORCHRUN=1   # Bắt buộc khi dùng --deepspeed, dù chỉ 1 GPU

# MODEL_PATH=/data/yuu/ai-data/yuu/llm/weights/Qwen/Qwen2.5-VL-3B-Instruct
MODEL_PATH=/data/yuu/ai-data/yuu/weights/Qwen/Qwen2.5-VL-3B-Instruct

llamafactory-cli train \
    --model_name_or_path ${MODEL_PATH} \
    --image_max_pixels 11289600 \
    --video_max_pixels 16384 \
    --trust_remote_code \
    --stage sft \
    --do_train \
    --finetuning_type full \
    --freeze_vision_tower true \
    --freeze_multi_modal_projector true \
    --freeze_language_model false \
    --deepspeed examples/deepspeed/ds_z3_config.json \
    --dataset data_10k__prompt_layout_all_en,data_10k__prompt_layout_only_en  \
    --template qwen2_vl \
    --cutoff_len 88200 \
    --max_samples 100000 \
    --overwrite_cache \
    --preprocessing_num_workers 16 \
    --dataloader_num_workers 4 \
    --output_dir saves/qwen2_5vl-3b/full/sft \
    --logging_steps 10 \
    --save_steps 100 \
    --plot_loss \
    --overwrite_output_dir \
    --save_only_model false \
    --report_to none \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-5 \
    --num_train_epochs 30.0 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --bf16 \
    --ddp_timeout 180000000
