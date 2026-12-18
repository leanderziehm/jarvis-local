import os
from llama_cpp import Llama

llm = Llama.from_pretrained(
    repo_id="LiquidAI/LFM2.5-350M-GGUF",
    filename="*Q4_K_M.gguf",  # Or "LFM2.5-350M-QAD-Q4_0.gguf"
    n_gpu_layers=0,  # Force CPU-only execution
    n_ctx=4096,  # Model supports up to 32768
    n_threads=os.cpu_count(),  # Use all physical CPU cores
    verbose=False,
)

response = llm.create_chat_completion(
    messages=[{"role": "user", "content": "Explain list comprehensions in 2 sentences."}],
    temperature=0.1,
    top_k=50,
    repeat_penalty=1.05,
    max_tokens=256,
)

print(response["choices"][0]["message"]["content"])

