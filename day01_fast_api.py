import asyncio

from fastapi import FastAPI

from pydantic import BaseModel, Field

from day03_qa import router as qa_router

app = FastAPI(title = "AI Agent API")
app.include_router(qa_router)

# 1. 定义请求数据结构

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    temperature: float = Field(default=0.7, ge=0.0, le=1.0)
    max_tokens: int = Field(default=2048, ge=1, le=8192)


# 2. 定义响应数据结构
class ChatResponse(BaseModel):
    answer: str
    success: bool

# 3. 模拟异步调用大模型
async def call_llm(message: str) -> str:
    await asyncio.sleep(3)
    return f"你提出的问题是：{message}"

# 4. 健康检查路由
@app.get("/health")
async def health():
    return {"status": "ok"}

# 5. Agent 聊天路由
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):

    answer = await call_llm(request.message)

    return ChatResponse(
        answer=answer,
        success=True
    )
