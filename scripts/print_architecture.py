import torch
from transformers import Qwen2_5_VLForConditionalGeneration
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "/data/yuu/ai-data/yuu/weights/Qwen/Qwen2.5-VL-3B-Instruct",
    torch_dtype=torch.bfloat16,   # hoặc torch.float32 nếu CPU không hỗ trợ bf16
    device_map={"": "cpu"},       # ép toàn bộ sang CPU
)

for name, module in model.named_modules():
    print(name, type(module))
