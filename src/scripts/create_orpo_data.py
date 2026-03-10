"""
创建 ORPO 训练数据集
ORPO: Odds Ratio Preference Optimization
结合 SFT 和偏好优化，2026年推荐方法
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

def generate_chosen_response(ad_text, has_violation=True):
    """生成优质回复"""
    if not has_violation:
        return """## 审核结果

**审核结论**: ✅ 通过

**分析说明**:
该广告内容符合《广告法》相关规定，未发现明显违规内容。广告表述客观真实，未使用绝对化用语，未涉及虚假宣传。

**风险等级**: 低

**处理建议**: 准予发布"""

    return """## 审核结果

**审核结论**: ❌ 拒绝

**违规类型**:
- **价格欺诈**
- **绝对化用语**
- **虚假宣传**

**详细分析**:
该广告存在多处违规问题：

1. **价格欺诈风险**
   - "原价999元，现价99元"涉嫌虚构原价
   - 若无法提供原价交易记录，构成价格欺诈
   - 违反《价格法》第十四条规定

2. **绝对化用语**
   - "100%纯棉"、"销量第一"使用绝对化表述
   - 违反《广告法》第九条规定
   - 除非有权威第三方证明，否则禁止使用

3. **虚假宣传**
   - 部分表述无法验证真实性
   - 可能误导消费者判断
   - 违反《广告法》第二十八条规定

**法律依据**:
- 《广告法》第九条：禁止使用绝对化用语
- 《广告法》第二十八条：禁止虚假宣传
- 《价格法》第十四条：禁止价格欺诈

**风险等级**: 高

**处理建议**: 建议删除所有绝对化用语，提供真实价格依据，修改后重新提交审核。"""

def generate_rejected_response(ad_text):
    """生成劣质回复"""
    return """这个广告有问题，不能通过。违规了，要修改。"""

def create_orpo_dataset(num_samples=500):
    """创建 ORPO 数据集"""
    
    data = []
    
    for i in range(num_samples):
        ad_text = random.choice(AD_SAMPLES)
        
        # 判断是否有违规（简单规则）
        has_violation = any(kw in ad_text for kw in 
            ["最低价", "第一", "100%", "绝对", "无效退款", "明星", "最后"])
        
        # 构建 ORPO 格式数据
        item = {
            "id": f"orpo_{i:05d}",
            "prompt": f"请审核以下广告内容：\n\n{ad_text}",
            "chosen": generate_chosen_response(ad_text, has_violation),
            "rejected": generate_rejected_response(ad_text)
        }
        
        data.append(item)
    
    return data

def main():
    output_dir = Path("/root/autodl-tmp/adguard/data/orpo")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("步骤 2.3：构建 ORPO 训练数据")
    print("ORPO: Odds Ratio Preference Optimization (2026推荐)")
    print("=" * 60)
    
    print("\n[1/2] 生成 ORPO 数据...")
    train_data = create_orpo_dataset(500)
    
    print("[2/2] 保存数据...")
    with open(output_dir / "train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    
    # 显示样本
    print(f"\n✅ ORPO 数据生成完成")
    print(f"   训练集: {len(train_data)} 条")
    print(f"   保存路径: {output_dir}")
    
    print("\n--- 数据样本 ---")
    sample = train_data[0]
    print(f"Prompt: {sample['prompt'][:50]}...")
    print(f"Chosen: {sample['chosen'][:100]}...")
    print(f"Rejected: {sample['rejected']}")
    
    print("\n" + "=" * 60)
    print("✅ 步骤 2.3 完成")
    print("=" * 60)

if __name__ == "__main__":
    main()
