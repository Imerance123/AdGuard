"""
AdGuard Web Demo
广告审核演示界面 - 支持图文多模态
"""

import os
import torch
import gradio as gr
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from PIL import Image

# 配置
MODEL_PATH = "/root/autodl-tmp/adguard/outputs/models/merged"
os.environ["HF_HOME"] = "/root/autodl-tmp/huggingface_cache"

# 加载模型
print("加载模型...")
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True,
)
model.eval()

processor = AutoProcessor.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    local_files_only=True,
)
print("✅ 模型加载完成")

def audit_text(ad_text):
    """审核纯文本广告"""
    if not ad_text.strip():
        return "请输入广告内容"
    
    prompt = f"""请审核以下广告内容：

{ad_text}

请按以下格式输出：
## 审核结论
## 违规项列表
## 风险等级
## 处理建议"""
    
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], return_tensors='pt', padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=500, do_sample=False)
    
    response = processor.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response

def audit_image_text(image, ad_text):
    """审核图文广告"""
    if not ad_text.strip():
        return "请输入广告内容"
    
    if image is None:
        # 没有图片，只审核文本
        return audit_text(ad_text)
    
    # 有图片，进行图文一致性检测
    prompt = f"""你是广告审核专家。请分析以下广告：

【广告文案】
{ad_text}

请结合图片内容，判断：
1. 图片内容是什么？
2. 图片和文案是否一致？
3. 是否存在违规内容？
4. 给出审核结论和处理建议。"""

    messages = [{
        'role': 'user',
        'content': [
            {'type': 'image', 'image': image},
            {'type': 'text', 'text': prompt}
        ]
    }]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors='pt', padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=500, do_sample=False)
    
    response = processor.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response

def describe_image(image):
    """描述图片内容"""
    if image is None:
        return "请上传图片"
    
    prompt = "请详细描述这张图片的内容，包括所有可见的文字、数字和视觉元素。"
    
    messages = [{
        'role': 'user',
        'content': [
            {'type': 'image', 'image': image},
            {'type': 'text', 'text': prompt}
        ]
    }]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors='pt', padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=300, do_sample=False)
    
    response = processor.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response

def check_consistency(image, ad_text):
    """检测图文一致性"""
    if image is None:
        return "请上传图片"
    if not ad_text.strip():
        return "请输入广告文案"
    
    prompt = f"""请判断以下广告的图文一致性：

【广告文案】
{ad_text}

请回答：
1. 图片内容是什么？
2. 文案描述的是什么？
3. 两者是否一致？
4. 如果不一致，具体是什么问题？"""

    messages = [{
        'role': 'user',
        'content': [
            {'type': 'image', 'image': image},
            {'type': 'text', 'text': prompt}
        ]
    }]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors='pt', padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=400, do_sample=False)
    
    response = processor.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response

# 示例广告
text_examples = [
    "限时特惠！原价999元，现价99元！全网最低价！",
    "XX品牌护肤品，温和配方，适合敏感肌。",
    "7天瘦10斤！无效全额退款！明星同款！",
    "新品上市！品质保证，欢迎选购。",
]

# 创建界面
with gr.Blocks(title="AdGuard - 广告审核系统") as demo:
    gr.Markdown("""
    # 🛡️ AdGuard - 广告审核系统
    
    基于 Qwen3-VL-8B 模型，使用 GRPO 算法微调的广告审核系统。
    
    **支持功能**：
    - 📝 纯文本广告审核
    - 🖼️ 图文广告审核
    - 🔍 图文一致性检测
    - 📷 图片内容描述
    """)
    
    with gr.Tab("📝 文本审核"):
        with gr.Row():
            with gr.Column():
                text_input = gr.Textbox(
                    label="广告内容",
                    placeholder="请输入广告文案...",
                    lines=5
                )
                text_btn = gr.Button("🔍 开始审核", variant="primary")
            
            with gr.Column():
                text_output = gr.Textbox(
                    label="审核结果",
                    lines=15
                )
        
        gr.Examples(
            examples=text_examples,
            inputs=text_input
        )
        
        text_btn.click(audit_text, inputs=text_input, outputs=text_output)
    
    with gr.Tab("🖼️ 图文审核"):
        gr.Markdown("上传广告图片和文案，进行图文一致性检测和违规审核")
        
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(
                    label="广告图片",
                    type="pil"
                )
                image_text_input = gr.Textbox(
                    label="广告文案",
                    placeholder="请输入广告文案...",
                    lines=3
                )
                image_btn = gr.Button("🔍 图文审核", variant="primary")
            
            with gr.Column():
                image_output = gr.Textbox(
                    label="审核结果",
                    lines=15
                )
        
        image_btn.click(audit_image_text, inputs=[image_input, image_text_input], outputs=image_output)
    
    with gr.Tab("🔍 一致性检测"):
        gr.Markdown("检测广告图片与文案是否一致")
        
        with gr.Row():
            with gr.Column():
                consistency_image = gr.Image(
                    label="广告图片",
                    type="pil"
                )
                consistency_text = gr.Textbox(
                    label="广告文案",
                    placeholder="请输入广告文案...",
                    lines=3
                )
                consistency_btn = gr.Button("🔍 检测一致性", variant="primary")
            
            with gr.Column():
                consistency_output = gr.Textbox(
                    label="检测结果",
                    lines=12
                )
        
        consistency_btn.click(check_consistency, inputs=[consistency_image, consistency_text], outputs=consistency_output)
    
    with gr.Tab("📷 图片描述"):
        gr.Markdown("描述广告图片中的内容")
        
        with gr.Row():
            with gr.Column():
                describe_image_input = gr.Image(
                    label="上传图片",
                    type="pil"
                )
                describe_btn = gr.Button("📷 描述图片", variant="primary")
            
            with gr.Column():
                describe_output = gr.Textbox(
                    label="图片描述",
                    lines=10
                )
        
        describe_btn.click(describe_image, inputs=describe_image_input, outputs=describe_output)
    
    with gr.Tab("ℹ️ 关于"):
        gr.Markdown("""
        ## 关于 AdGuard
        
        **模型**: Qwen3-VL-8B-Instruct
        
        **训练方法**: GRPO (Group Relative Policy Optimization)
        
        **训练数据**: 300 条广告审核样本
        
        **功能**:
        - 广告合规性检测
        - 图文一致性检测
        - 违规类型识别
        - 风险等级评估
        - 修改建议生成
        
        **技术栈**:
        - PyTorch + Transformers
        - PEFT (LoRA)
        - TRL (GRPO)
        - Gradio
        """)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=6006, share=False)
