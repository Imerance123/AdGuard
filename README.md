# 🛡️ AdGuard - 智能广告审核系统

基于 Qwen3-VL-8B 多模态大模型，使用 GRPO 算法微调的广告审核系统。

## ✨ 功能特性

- **📝 文本审核**：检测广告文案中的违规内容
- **🖼️ 图文审核**：支持图片+文案的综合审核
- **🔍 一致性检测**：检测广告图片与文案是否一致
- **📷 图片理解**：识别图片中的文字和数字

### 支持检测的违规类型

| 违规类型 | 说明 |
|---------|------|
| 价格欺诈 | 虚构原价、虚假折扣 |
| 虚假宣传 | 夸大效果、虚假承诺 |
| 绝对化用语 | "全网最低"、"销量第一"等 |
| 违禁词 | 敏感词汇、不当表述 |

## 🚀 快速开始

### 环境要求

- Python 3.10+
- CUDA 11.8+
- GPU 显存：16GB+（推荐 24GB+）

### 安装步骤

```bash
# 1. 克隆项目
git clone https://github.com/Imerance123/AdGuard.git
cd AdGuard

# 2. 创建虚拟环境
conda create -n adguard python=3.11
conda activate adguard

# 3. 安装依赖
pip install -r requirements.txt

# 4. 配置环境变量（可选）
cp .env.template .env
# 编辑 .env 填入必要配置

# 5. 下载模型（首次运行会自动下载）
# 或手动下载到 models/ 目录

# 启动 Web Demo（带界面的演示版本）
python demo/app.py

# 或启动 API 服务（供其他程序调用）
python -m uvicorn api.server:app --host 0.0.0.0 --port 8000

项目说明
基础模型Qwen/Qwen3-VL-8B-Instruct
训练方法GRPO
训练数据300 条广告审核样本
可训练参数15.3M (0.17%)

AdGuard/
├── api/ # API 服务代码
├── demo/ # Web Demo 前端界面
├── src/ # 核心算法代码
├── configs/ # 配置文件目录
├── docs/ # 项目文档
├── requirements.txt # 依赖列表
└── README.md # 项目说明

技术栈
PyTorch + Transformers（模型加载与推理）
TRL (GRPO)（模型微调）
PEFT (LoRA)（高效微调）
FastAPI + Gradio（API 与可视化界面）

