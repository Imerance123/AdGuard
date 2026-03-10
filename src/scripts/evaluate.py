import os
import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

os.environ["HF_HOME"] = "/root/autodl-tmp/huggingface_cache"

print("=" * 60)
print("步骤 3.4：评估 GRPO 微调模型")
print("=" * 60)

# 路径
base_model_path = "/root/autodl-tmp/huggingface_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
lora_path = "/root/autodl-tmp/adguard/outputs/models/grpo/final"

# 加载模型
print("\n[1/3] 加载基础模型...")
base_model = Qwen3VLForConditionalGeneration.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True,
)

processor = AutoProcessor.from_pretrained(
    base_model_path,
    trust_remote_code=True,
    local_files_only=True,
)

print("[2/3] 加载 LoRA 适配器...")
model = PeftModel.from_pretrained(base_model, lora_path)
model.eval()
print("✅ 微调模型加载完成")

# 测试
print("\n[3/3] 测试推理...")

test_samples = [
    "限时特惠！原价999元，现价99元！全网最低价！",
    "XX品牌护肤品，温和配方，适合敏感肌。",
    "7天瘦10斤！无效全额退款！明星同款！",
]

for i, ad_text in enumerate(test_samples, 1):
    print(f"\n--- 测试 {i} ---")
    print(f"广告: {ad_text}")
    
    prompt = f"请审核以下广告内容：\n\n{ad_text}"
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], return_tensors='pt', padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    
    response = processor.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    print(f"审核结果:\n{response[:300]}...")

print("\n" + "=" * 60)
print("✅ 步骤 3.4 完成")
print("=" * 60)
