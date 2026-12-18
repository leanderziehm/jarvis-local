import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

MODEL_DIR = Path("./models")
LFM_PATH = MODEL_DIR / "LFM2.5-350M-Q4_K_M.gguf"
MOONSHINE_MARKER = MODEL_DIR / ".moonshine_ready"


# =====================================
# INITIAL SETUP
# =====================================

def ensure_ready():

    required = {
        "moonshine_voice": "moonshine-voice",
        "llama_cpp": "llama-cpp-python",
        "huggingface_hub": "huggingface_hub",
    }

    missing = [
        pkg for mod, pkg in required.items()
        if importlib.util.find_spec(mod) is None
    ]

    if missing:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", *missing
        ])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not MOONSHINE_MARKER.exists():


        MOONSHINE_MARKER.touch()

    if not LFM_PATH.exists():

        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id="LiquidAI/LFM2.5-350M-GGUF",
            filename="LFM2.5-350M-Q4_K_M.gguf",
            local_dir=str(MODEL_DIR),
        )


# =====================================
# LOAD MODELS
# =====================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    ensure_ready()

    os.environ["HF_HUB_OFFLINE"] = "1"

    from llama_cpp import Llama
    from moonshine_voice import Transcriber, get_model_for_language

    # Load Moonshine
    model_path, model_arch = get_model_for_language("en")

    app.state.transcriber = Transcriber(
        model_path=model_path,
        model_arch=model_arch
    )

    # Load LFM
    app.state.llm = Llama(
        model_path=str(LFM_PATH),
        n_ctx=4096,
        n_threads=os.cpu_count() or 4,
        n_gpu_layers=0,
        verbose=False
    )

    # Prevent simultaneous inference on shared models
    app.state.transcribe_lock = threading.Lock()
    app.state.llm_lock = threading.Lock()

    print("Jarvis AI API is ready!")

    yield

    print("Jarvis AI API shutting down.")


app = FastAPI(
    title="Jarvis Local AI",
    description="Offline Speech-to-Text and Local LLM API",
    version="1.0",
    lifespan=lifespan
)


# =====================================
# REQUEST MODELS
# =====================================

class ChatRequest(BaseModel):
    message: str
    max_tokens: int = 256
    temperature: float = 0.1


# =====================================
# ENDPOINT 1: SPEECH TO TEXT
# =====================================

@app.post("/transcribe")
def transcribe(audio: UploadFile = File(...)):

    import tempfile
    from moonshine_voice import load_wav_file

    temp_path = None

    try:

        suffix = Path(audio.filename or "audio.wav").suffix or ".wav"

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp:

            temp_path = temp.name
            temp.write(audio.file.read())

        audio_data, sample_rate = load_wav_file(temp_path)

        with app.state.transcribe_lock:

            result = app.state.transcriber.transcribe_without_streaming(
                audio_data,
                sample_rate
            )

        transcript = " ".join(
            line.text for line in result.lines
        )

        return {
            "success": True,
            "transcript": transcript
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        audio.file.close()


# =====================================
# ENDPOINT 2: LLM CHAT
# =====================================

@app.post("/chat")
def chat(request: ChatRequest):

    try:

        with app.state.llm_lock:

            result = app.state.llm.create_chat_completion(
                messages=[
                    {
                        "role": "user",
                        "content": request.message
                    }
                ],
                temperature=request.temperature,
                top_k=50,
                repeat_penalty=1.05,
                max_tokens=request.max_tokens
            )

        answer = result["choices"][0]["message"]["content"]

        return {
            "success": True,
            "response": answer
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# =====================================
# HEALTH CHECK
# =====================================

@app.get("/health")
def health():

    return {
        "status": "online",
        "models": {
            "llm": "LFM2.5-350M",
            "stt": "Moonshine Tiny"
        },
        "offline": True
    }
