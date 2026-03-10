"""
AdGuard API 服务
广告审核 API
"""

import os
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from contextlib import asynccontextmanager

from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

# 配置
MODEL_PATH = "/root/autodl-tmp/adguard/outputs/models/merged"
os.environ["HF_HOME"] = "/root/autodl-tmp/huggingface_cache"

# 全局变量
model = None
processor = None

# 请求模型
class AuditRequest(BaseModel):
    ad_text: str
    image_url: Optional[str] = None

# 响应模型
class AuditResponse(BaseModel):
    result: str
    conclusion: str
    risk_level: str

# 生命周期管理
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, processor
    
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
    yield
    
    print("清理资源...")

# 创建应用
app = FastAPI(
    title="AdGuard API",
    description="广告审核 API 服务",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/")
async def root():
    return {"message": "AdGuard API 服务运行中", "status": "ok"}

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.post("/audit", response_model=AuditResponse)
async def audit_ad(request: AuditRequest):
    """审核广告内容"""
    global model, processor
    
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    # 构建提示词
    prompt = f"""请审核以下广告内容：

{request.ad_text}

请按以下格式输出：
1. 审核结论（通过/需修改/拒绝）
2. 违规项列表
3. 风险等级（低/中/高）
4. 处理建议"""

    # 生成回复
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], return_tensors='pt', padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=500, do_sample=False)
    
    response = processor.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    
    # 提取结论和风险等级
    conclusion = "需审核"
    risk_level = "中"
    
    if "通过" in response and "拒绝" not in response:
        conclusion = "通过"
        risk_level = "低"
    elif "拒绝" in response:
        conclusion = "拒绝"
        risk_level = "高"
    
    return AuditResponse(
        result=response,
        conclusion=conclusion,
        risk_level=risk_level
    )

@app.post("/audit/simple")
async def simple_audit(request: AuditRequest):
    """简单审核接口"""
    global model, processor
    
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    prompt = f"请简要判断以下广告是否违规：\n\n{request.ad_text}\n\n请回答：合规/违规，并简述理由。"
    
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], return_tensors='pt', padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    
    response = processor.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    
    return {"result": response}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
