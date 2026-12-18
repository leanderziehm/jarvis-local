import os
from fastapi import FastAPI
from pydantic import BaseModel
from llama_cpp import Llama

app = FastAPI(title="Jarvis Local AI API")

# Load model once when the application starts
llm = Llama.from_pretrained(
    repo_id="LiquidAI/LFM2.5-350M-GGUF",
    filename="*Q4_K_M.gguf",
    n_gpu_layers=0,
    n_ctx=4096,
    n_threads=os.cpu_count(),
    verbose=False,
)

class ChatRequest(BaseModel):
    message: str
    max_tokens: int = 256
    temperature: float = 0.1

class ChatResponse(BaseModel):
    response: str

@app.get("/")
def home():
    return {"status": "online", "model": "LFM2.5-350M"}

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    result = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": request.message
            }
        ],
        temperature=request.temperature,
        top_k=50,
        repeat_penalty=1.05,
        max_tokens=request.max_tokens,
    )

    answer = result["choices"][0]["message"]["content"]

    return {
        "response": answer
    }
