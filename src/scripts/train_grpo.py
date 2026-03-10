"""
GRPO 训练脚本
Group Relative Policy Optimization
"""

import os
import torch
import json
from pathlib import Path
from datasets import Dataset
from transformers import (
    Qwen3VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import GRPOTrainer, GRPOConfig

# 设置环境变量
os.environ["HF_HOME"] = "/root/autodl-tmp/huggingface_cache"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["WANDB_DISABLED"] = "true"

# 使用本地模型路径
LOCAL_MODEL_PATH = "/root/autodl-tmp/huggingface_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"

def load_grpo_data(data_path: str):
    """加载 GRPO 数据"""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 转换为 Dataset 格式
    dataset_dict = {
        "prompt": [],
        "responses": []  # 使用 responses
    }
    
    for item in data:
        dataset_dict["prompt"].append(item["prompt"])
        dataset_dict["responses"].append(item["responses"])
    
    return Dataset.from_dict(dataset_dict)

def reward_func(prompts, completions, completion_ids=None, **kwargs):
    """
    奖励函数：评估回复质量
    completions 由 GRPO 生成，不是数据集中的字段
    """
    rewards = []
    for completion in completions:
        # 基础奖励：回复长度
        length_reward = len(completion) / 500.0
        
        # 专业度奖励：包含关键词
        professional_keywords = ["审核结果", "违规", "广告法", "风险等级", "处理建议"]
        keyword_reward = sum(1 for kw in professional_keywords if kw in completion) * 0.2
        
        # 结构奖励：包含 Markdown 格式
        structure_reward = 0.1 if "##" in completion else 0
        
        # 总奖励
        total_reward = length_reward + keyword_reward + structure_reward
        rewards.append(total_reward)
    
    return rewards

def main():
    print("=" * 60)
    print("步骤 3.3：GRPO 训练")
    print("Group Relative Policy Optimization")
    print("=" * 60)
    
    # 使用本地模型路径
    model_path = LOCAL_MODEL_PATH
    output_dir = Path("/root/autodl-tmp/adguard/outputs/models/grpo")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n使用本地模型: {model_path}")
    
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
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    )
    
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    
    tokenizer = processor.tokenizer
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print("✅ 模型加载完成")
    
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
    train_dataset = load_grpo_data("/root/autodl-tmp/adguard/data/grpo/train.json")
    print(f"✅ 训练数据: {len(train_dataset)} 条")
    
    # GRPO 训练配置
    print("\n[5/5] 开始训练...")
    
    grpo_config = GRPOConfig(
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
        max_completion_length=256,
        beta=0.1,
        num_generations=4,
        report_to="none",
    )
    
    # 创建训练器
    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        reward_funcs=reward_func,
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
