"""
合并 LoRA 适配器到基础模型
"""

import os
import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

os.environ["HF_HOME"] = "/root/autodl-tmp/huggingface_cache"

print("=" * 60)
print("步骤 4.1：合并 LoRA 适配器")
print("=" * 60)

# 路径
base_model_path = "/root/autodl-tmp/huggingface_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
lora_path = "/root/autodl-tmp/adguard/outputs/models/grpo/final"
output_path = "/root/autodl-tmp/adguard/outputs/models/merged"

# 加载基础模型
print("\n[1/4] 加载基础模型...")
base_model = Qwen3VLForConditionalGeneration.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True,
)

# 加载 LoRA 适配器
print("[2/4] 加载 LoRA 适配器...")
model = PeftModel.from_pretrained(base_model, lora_path)

# 合并模型
print("[3/4] 合并模型...")
merged_model = model.merge_and_unload()

# 保存合并后的模型
print("[4/4] 保存合并后的模型...")
merged_model.save_pretrained(output_path, safe_serialization=True)

# 保存 processor
processor = AutoProcessor.from_pretrained(
    base_model_path,
    trust_remote_code=True,
    local_files_only=True,
)
processor.save_pretrained(output_path)

print(f"\n✅ 模型合并完成！")
print(f"   保存路径: {output_path}")

# 检查文件
import os
files = os.listdir(output_path)
print(f"\n   文件列表:")
for f in files:
    size = os.path.getsize(os.path.join(output_path, f))
    print(f"   - {f} ({size / 1024 / 1024:.1f} MB)")

print("\n" + "=" * 60)
print("✅ 步骤 4.1 完成")
print("=" * 60)
