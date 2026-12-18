import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import threading

from pathlib import Path
from contextlib import asynccontextmanager
from starlette.background import BackgroundTask

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from pathlib import Path

# =====================================
# CONFIGURATION
# =====================================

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
            sys.executable,
            "-m",
            "pip",
            "install",
            *missing
        ])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Check eSpeak NG
    if not shutil.which("espeak-ng"):
        raise RuntimeError(
            "eSpeak NG not installed. Install using: "
            "dnf install espeak-ng -y"
        )

    # Download Moonshine model automatically
    if not MOONSHINE_MARKER.exists():

        MOONSHINE_MARKER.touch()

    # Download LFM model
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

    from moonshine_voice import (
        Transcriber,
        get_model_for_language
    )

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

    # Thread locks
    app.state.transcribe_lock = threading.Lock()

    app.state.llm_lock = threading.Lock()

    print("Jarvis AI API is ready!")

    yield

    print("Jarvis AI API shutting down.")


# =====================================
# FASTAPI APPLICATION
# =====================================

app = FastAPI(
    title="Jarvis Local AI",
    description="Offline Speech-to-Text, Local LLM and Text-to-Speech API",
    version="2.0",
    lifespan=lifespan
)


# =====================================
# REQUEST MODELS
# =====================================

class ChatRequest(BaseModel):

    message: str

    max_tokens: int = Field(default=256, ge=1, le=4096)

    temperature: float = Field(default=0.1, ge=0, le=2)


class SpeakRequest(BaseModel):

    text: str

    voice: str = "en-us"

    speed: int = Field(default=150, ge=80, le=450)


# =====================================
# ENDPOINT 1: SPEECH TO TEXT
# =====================================

@app.post("/transcribe")
def transcribe(audio: UploadFile = File(...)):

    from moonshine_voice import load_wav_file

    temp_path = None

    try:

        suffix = Path(audio.filename or "audio.wav").suffix or ".wav"

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp:

            temp_path = temp.name
            shutil.copyfileobj(audio.file, temp)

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
# ENDPOINT 3: TEXT TO SPEECH (eSpeak NG)
# =====================================
@app.post("/speak")
def speak(request: SpeakRequest):

    temp_path = None

    try:

        if not request.text.strip():
            raise HTTPException(
                status_code=400,
                detail="Text cannot be empty"
            )

        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp:

            temp_path = temp.name

        subprocess.run(
            [
                "espeak-ng",
                "-v", request.voice,
                "-s", str(request.speed),
                "-w", temp_path,
                "--stdin"
            ],
            input=request.text,
            check=True,
            capture_output=True,
            text=True
        )

        return FileResponse(
            path=temp_path,
            media_type="audio/wav",
            filename="jarvis_speech.wav",
            background=BackgroundTask(os.remove, temp_path)
        )

    except HTTPException:
        raise

    except subprocess.CalledProcessError as e:

        raise HTTPException(
            status_code=400,
            detail=e.stderr or "eSpeak NG voice error"
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
# =====================================
# ENDPOINT 4: AVAILABLE VOICES
# =====================================

@app.get("/voices")
def voices():

    try:

        result = subprocess.run(
            ["espeak-ng", "--voices"],
            check=True,
            capture_output=True,
            text=True
        )

        return {
            "success": True,
            "voices": result.stdout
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
            "stt": "Moonshine Tiny",
            "tts": "eSpeak NG"
        },

        "offline": True
    }
@app.get("/")
async def index():
    return FileResponse(Path(__file__).parent / "index.html")
