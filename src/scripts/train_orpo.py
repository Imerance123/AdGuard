"""
ORPO 训练脚本
Odds Ratio Preference Optimization
"""

import os
import torch
import json
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import ORPOTrainer, ORPOConfig

# 设置环境变量
os.environ["HF_HOME"] = "/root/autodl-tmp/huggingface_cache"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def load_data(data_path: str):
    """加载数据"""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 转换为 Dataset 格式
    dataset_dict = {
        "prompt": [],
        "chosen": [],
        "rejected": []
    }
    
    for item in data:
        dataset_dict["prompt"].append(item["prompt"])
        dataset_dict["chosen"].append(item["chosen"])
        dataset_dict["rejected"].append(item["rejected"])
    
    return Dataset.from_dict(dataset_dict)

def main():
    print("=" * 60)
    print("步骤 3.3：ORPO 训练")
    print("=" * 60)
    
    # 模型路径
    model_name = "Qwen/Qwen3-VL-8B-Instruct"
    output_dir = Path("/root/autodl-tmp/adguard/outputs/models/orpo")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 量化配置
    print("\n[1/5] 配置量化...")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    
    # 加载模型
    print("\n[2/5] 加载模型...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    
    # 确保 pad_token 存在
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"✅ 模型加载完成")
    
    # 准备模型进行 k-bit 训练
    print("\n[3/5] 配置 LoRA...")
    model = prepare_model_for_kbit_training(model)
    
    # LoRA 配置
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 加载数据
    print("\n[4/5] 加载训练数据...")
    train_dataset = load_data("/root/autodl-tmp/adguard/data/orpo/train.json")
    print(f"✅ 训练数据: {len(train_dataset)} 条")
    
    # ORPO 训练配置
    print("\n[5/5] 开始训练...")
    
    orpo_config = ORPOConfig(
        output_dir=str(output_dir),
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=5e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        optim="adamw_torch",
        max_length=512,
        max_prompt_length=256,
        beta=0.1,
    )
    
    # 创建训练器
    trainer = ORPOTrainer(
        model=model,
        args=orpo_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )
    
    # 开始训练
    trainer.train()
    
    # 保存模型
    print("\n保存模型...")
    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(str(output_dir / "final"))
    
    print(f"\n✅ 训练完成！模型保存至: {output_dir / 'final'}")
    print("=" * 60)

if __name__ == "__main__":
    main()
