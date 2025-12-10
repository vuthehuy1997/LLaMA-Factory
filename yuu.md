pip install -e ".[torch,metrics]" --no-build-isolation
# download 

huggingface-cli download google/medgemma-4b-it --local-dir /data/yuu/ai-data/yuu/weights/medgemma-4b-it


# Flow finetune
create data json and data folder in data/
add data in dataset_info.json
bash examples/train_lora/qwen2_5vl_lora_sft.sh
bash examples/train_full/qwen2_5vl_full_sft.sh

llamafactory-cli export examples/merge_lora/qwen2_5vl_lora_sft.yaml 

# Test
CUDA_VISIBLE_DEVICES=1 API_PORT=8000 llamafactory-cli api examples/inference/qwen2_5vl_lora_sft.yaml infer_backend=vllm vllm_enforce_eager=true
CUDA_VISIBLE_DEVICES=1 API_PORT=8000 llamafactory-cli api examples/inference/qwen2_5vl.yaml infer_backend=vllm
bash run.sh

run test_api.ipynb



# Med
conda activate /data/yuu/ai-data/yuu/envs/llamafactory/
bash examples/train_lora/qwen2_5vl_lora_sft_med.sh
bash examples/train_lora/qwen2_5vl_lora_sft_med_custom.sh
bash examples/train_lora/qwen2_5vl_lora_sft_med_gemma.sh
eval: 
CUDA_VISIBLE_DEVICES=3 llamafactory-cli train examples/train_lora/qwen2_5vl_lora_sft_med_eval.yaml



# qwen 2.5 vl 3b
image-text-to-text
***** predict metrics *****
  predict_bleu-4                 =     44.812
  predict_model_preparation_time =     0.0069
  predict_rouge-1                =    50.3956
  predict_rouge-2                =    32.2694
  predict_rouge-l                =    45.7504
  predict_runtime                = 0:00:30.26
  predict_samples_per_second     =      1.652
  predict_steps_per_second       =      1.652

image-to-text
***** predict metrics *****
  predict_bleu-4                 =    19.0464
  predict_model_preparation_time =     0.0067
  predict_rouge-1                =    27.7668
  predict_rouge-2                =    11.1851
  predict_rouge-l                =    25.6809
  predict_runtime                = 0:00:20.54
  predict_samples_per_second     =      2.433
  predict_steps_per_second       =      2.433

text-to-text
***** predict metrics *****
  predict_bleu-4                 =     1.4765
  predict_model_preparation_time =     0.0069
  predict_rouge-1                =    11.1853
  predict_rouge-2                =     0.2581
  predict_rouge-l                =    10.5486
  predict_runtime                = 0:00:08.49
  predict_samples_per_second     =      5.884
  predict_steps_per_second       =      5.884

# gemma
image-text-to-text
***** predict metrics *****
  predict_bleu-4                 =    42.5888
  predict_model_preparation_time =      0.007
  predict_rouge-1                =     53.021
  predict_rouge-2                =    32.9249
  predict_rouge-l                =    49.7676
  predict_runtime                = 0:00:31.66
  predict_samples_per_second     =      1.579
  predict_steps_per_second       =      1.579

image-to-text
***** predict metrics *****
  predict_bleu-4                 =    18.1592
  predict_model_preparation_time =     0.0069
  predict_rouge-1                =    24.1792
  predict_rouge-2                =       8.28
  predict_rouge-l                =     21.354
  predict_runtime                = 0:00:31.58
  predict_samples_per_second     =      1.583
  predict_steps_per_second       =      1.583

text-to-text
***** predict metrics *****
  predict_bleu-4                 =     40.445
  predict_model_preparation_time =     0.0087
  predict_rouge-1                =    50.9339
  predict_rouge-2                =    30.0593
  predict_rouge-l                =    46.3806
  predict_runtime                = 0:00:38.36
  predict_samples_per_second     =      1.303
  predict_steps_per_second       =      1.303

# custom qwen 2.5 vl 3b with 
sft_med_text2text_adapter
***** predict metrics *****
  predict_bleu-4                 =    60.3209
  predict_model_preparation_time =     0.0066
  predict_rouge-1                =    65.6606
  predict_rouge-2                =    51.3306
  predict_rouge-l                =    62.0953
  predict_runtime                = 0:00:29.07
  predict_samples_per_second     =       1.72
  predict_steps_per_second       =       1.72

sft_med_image_text2text_adapter
***** predict metrics *****
  predict_bleu-4                 =    44.2967
  predict_model_preparation_time =     0.0068
  predict_rouge-1                =    53.5266
  predict_rouge-2                =    33.6938
  predict_rouge-l                =    49.6905
  predict_runtime                = 0:00:28.28
  predict_samples_per_second     =      1.768
  predict_steps_per_second       =      1.768

sft_med_image_text2text_adapter_custom
***** predict metrics *****
  predict_bleu-4                 =     43.351
  predict_model_preparation_time =     0.0067
  predict_rouge-1                =    50.8985
  predict_rouge-2                =    31.3071
  predict_rouge-l                =    47.2778
  predict_runtime                = 0:00:28.26
  predict_samples_per_second     =      1.769
  predict_steps_per_second       =      1.769