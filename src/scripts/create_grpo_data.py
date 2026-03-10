"""
创建 GRPO 训练数据集
Group Relative Policy Optimization
"""

import json
import random
from pathlib import Path

# 广告样本
AD_SAMPLES = [
    "限时特惠！原价999元，现价99元！100%纯棉，销量第一！",
    "全网最低价！绝对正品！错过后悔一辈子！",
    "7天瘦10斤！无效全额退款！明星同款！",
    "XX品牌智能手表，原价1299元，现价199元！销量突破100万台！",
    "最后4小时！仅剩100件！抢完即止！",
    "医生推荐！效果显著！100%有效！",
    "全网销量第一！用户好评率99.9%！",
    "明星代言！绝对正品！假一赔十！",
    "XX品牌护肤品，温和配方，适合敏感肌。",
    "新品上市！品质保证，欢迎选购！",
]

def generate_excellent_response(ad_text, has_violation=True):
    if not has_violation:
        return """## 审核结果

**审核结论**: ✅ 通过

**分析说明**: 该广告内容符合《广告法》相关规定，未发现明显违规内容。

**风险等级**: 低

**处理建议**: 准予发布"""

    return """## 审核结果

**审核结论**: ❌ 拒绝

**违规类型**: 价格欺诈、绝对化用语、虚假宣传

**详细分析**: 该广告存在多处违规问题，违反《广告法》第九条、第二十八条规定。

**风险等级**: 高

**处理建议**: 建议修改违规内容后重新提交审核。"""

def generate_good_response(ad_text, has_violation=True):
    if not has_violation:
        return """## 审核结果

**审核结论**: ✅ 通过

**处理建议**: 准予发布。"""

    return """## 审核结果

**审核结论**: ❌ 拒绝

**违规类型**: 价格欺诈、绝对化用语

**处理建议**: 修改违规内容后重新提交。"""

def generate_poor_response(ad_text):
    return """这个广告有问题，存在违规内容，需要修改。"""

def generate_bad_response(ad_text):
    return """广告违规，不通过。"""

def create_grpo_dataset(num_samples=300):
    data = []
    
    for i in range(num_samples):
        ad_text = random.choice(AD_SAMPLES)
        
        has_violation = any(kw in ad_text for kw in 
            ["最低价", "第一", "100%", "绝对", "无效退款", "明星", "最后"])
        
        # 使用 responses 而不是 completions
        responses = [
            generate_excellent_response(ad_text, has_violation),
            generate_good_response(ad_text, has_violation),
            generate_poor_response(ad_text),
            generate_bad_response(ad_text),
        ]
        
        item = {
            "id": f"grpo_{i:05d}",
            "prompt": f"请审核以下广告内容：\n\n{ad_text}",
            "responses": responses  # 改名
        }
        
        data.append(item)
    
    return data

def main():
    output_dir = Path("/root/autodl-tmp/adguard/data/grpo")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("步骤 2.3：构建 GRPO 训练数据")
    print("=" * 60)
    
    print("\n[1/2] 生成 GRPO 数据...")
    train_data = create_grpo_dataset(300)
    
    print("[2/2] 保存数据...")
    with open(output_dir / "train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ GRPO 数据生成完成")
    print(f"   训练集: {len(train_data)} 条")
    print(f"   保存路径: {output_dir}")
    
    print("\n" + "=" * 60)
    print("✅ 步骤 2.3 完成")
    print("=" * 60)

if __name__ == "__main__":
    main()
