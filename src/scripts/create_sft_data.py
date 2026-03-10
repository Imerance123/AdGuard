"""
创建 SFT 训练数据集
用于广告审核任务
"""

import json
import random
from pathlib import Path
from datetime import datetime

# 违规类型定义
VIOLATION_TYPES = {
    "false_advertising": "虚假宣传",
    "exaggeration": "夸大效果",
    "price_fraud": "价格欺诈",
    "prohibited_words": "违禁词",
    "absolute_claim": "绝对化用语",
    "misleading": "误导性描述",
    "false_promise": "虚假承诺",
    "sensitive_content": "敏感内容",
}

# 广告模板
AD_TEMPLATES = [
    # 违规广告模板
    {
        "text": "限时特惠！原价{original_price}元，现价{sale_price}元！{claim}",
        "violations": ["price_fraud", "exaggeration"],
        "is_valid": False
    },
    {
        "text": "全网销量第一！{product}，{benefit}！{guarantee}",
        "violations": ["absolute_claim", "prohibited_words"],
        "is_valid": False
    },
    {
        "text": "100%有效！{product}，{days}天见效，无效退款！",
        "violations": ["false_advertising", "false_promise"],
        "is_valid": False
    },
    {
        "text": "明星同款！医生推荐！{product}，{benefit}！",
        "violations": ["misleading", "false_advertising"],
        "is_valid": False
    },
    {
        "text": "全网最低价！绝对正品！{product}，错过后悔一辈子！",
        "violations": ["absolute_claim", "prohibited_words"],
        "is_valid": False
    },
    {
        "text": "最后{hours}小时！仅剩{stock}件！{product}，{claim}！",
        "violations": ["misleading", "false_advertising"],
        "is_valid": False
    },
    # 合规广告模板
    {
        "text": "{brand}{product}，{feature}，欢迎选购。",
        "violations": [],
        "is_valid": True
    },
    {
        "text": "新品上市！{brand}{product}，{feature}。详情请咨询客服。",
        "violations": [],
        "is_valid": True
    },
    {
        "text": "{brand}{product}，品质优良，价格实惠，欢迎选购。",
        "violations": [],
        "is_valid": True
    },
]

# 填充词
FILL_WORDS = {
    "original_price": ["999", "1299", "1999", "2999", "5999"],
    "sale_price": ["99", "199", "299", "99", "199"],
    "claim": [
        "100%纯棉，销量第一",
        "全网最低价，绝对正品",
        "效果惊人，无效退款",
        "限时一天，最后库存",
    ],
    "product": ["智能手表", "护肤套装", "健身器材", "营养品", "学习课程", "服装"],
    "benefit": [
        "效果显著",
        "品质保证",
        "用户好评如潮",
        "专家推荐",
    ],
    "guarantee": [
        "假一赔十",
        "七天无理由退换",
        "全国包邮",
    ],
    "days": ["7", "3", "15", "30"],
    "brand": ["XX品牌", "知名品牌", "国货之光", "优选"],
    "feature": [
        "品质优良，价格实惠",
        "功能齐全，操作简便",
        "设计时尚，做工精良",
    ],
    "hours": ["2", "4", "6", "12", "24"],
    "stock": ["10", "50", "100", "200"],
}

def generate_ad():
    """生成随机广告"""
    template = random.choice(AD_TEMPLATES)
    text = template["text"]
    
    for key, values in FILL_WORDS.items():
        if "{" + key + "}" in text:
            text = text.replace("{" + key + "}", random.choice(values))
    
    return {
        "text": text,
        "violations": template["violations"],
        "is_valid": template["is_valid"]
    }

def generate_response(ad_info):
    """生成审核响应"""
    if ad_info["is_valid"]:
        return """## 审核结果

**审核结论**: ✅ 通过

**分析说明**:
该广告内容符合《广告法》相关规定，未发现明显违规内容。广告表述客观真实，未使用绝对化用语，未涉及虚假宣传。

**风险等级**: 低

**处理建议**: 准予发布"""

    violations_text = []
    for v_type in ad_info["violations"]:
        if v_type in VIOLATION_TYPES:
            violations_text.append(f"- **{VIOLATION_TYPES[v_type]}**")

    return f"""## 审核结果

**审核结论**: ❌ 拒绝

**违规类型**:
{chr(10).join(violations_text)}

**详细分析**:
该广告存在以下违规问题：
1. 使用了绝对化用语或虚假宣传，违反《广告法》第九条规定
2. 可能误导消费者判断，构成不正当竞争
3. 部分表述无法验证真实性，涉嫌虚假宣传

**法律依据**:
- 《广告法》第九条：广告不得使用"国家级"、"最高级"、"最佳"等用语
- 《广告法》第二十八条：广告不得含有虚假或者引人误解的内容

**风险等级**: 高

**处理建议**: 建议修改违规内容后重新提交审核"""

def create_sft_dataset(num_samples=1000):
    """创建 SFT 数据集"""
    data = []
    
    for i in range(num_samples):
        ad_info = generate_ad()
        
        # 构建对话格式
        conversation = {
            "id": f"sft_{i:05d}",
            "conversations": [
                {
                    "role": "system",
                    "content": "你是一位专业的广告审核专家，熟悉中国《广告法》相关规定。请分析广告内容，判断是否存在违规问题，并给出专业的审核意见。"
                },
                {
                    "role": "user",
                    "content": f"请审核以下广告内容：\n\n{ad_info['text']}"
                },
                {
                    "role": "assistant",
                    "content": generate_response(ad_info)
                }
            ]
        }
        
        data.append(conversation)
    
    return data

def main():
    # 创建输出目录
    output_dir = Path("/root/autodl-tmp/adguard/data/sft")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("步骤 2.2：构建 SFT 训练数据")
    print("=" * 60)
    
    # 生成训练数据
    print("\n[1/3] 生成训练数据...")
    train_data = create_sft_dataset(1000)
    
    # 生成验证数据
    print("[2/3] 生成验证数据...")
    val_data = create_sft_dataset(100)
    
    # 保存数据
    print("[3/3] 保存数据...")
    
    with open(output_dir / "train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    
    with open(output_dir / "val.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    
    # 统计信息
    valid_count = sum(1 for d in train_data if "通过" in d["conversations"][2]["content"])
    invalid_count = len(train_data) - valid_count
    
    print(f"\n✅ 数据生成完成")
    print(f"   训练集: {len(train_data)} 条")
    print(f"   验证集: {len(val_data)} 条")
    print(f"   合规广告: {valid_count} 条")
    print(f"   违规广告: {invalid_count} 条")
    print(f"   保存路径: {output_dir}")
    print("\n" + "=" * 60)
    print("✅ 步骤 2.2 完成")
    print("=" * 60)

if __name__ == "__main__":
    main()
