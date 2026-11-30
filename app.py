"""
My Project | AI Integration API

Classroom architecture:
Client -> HTTP request -> FastAPI -> AI engine -> JSON response

Start the server:
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8999

Open interactive API documentation:
http://127.0.0.1:8999/docs

Endpoints:
GET  /health  - Check the server
POST /chat    - Send a text question to the AI
POST /voice   - Upload audio, transcribe it with local Whisper, and get an AI reply
"""

import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field


# STEP 1: Load settings from .env.
# Keep API keys on the backend. Never put the key in frontend code or GitHub.
load_dotenv()

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "tiny")
MAX_AUDIO_BYTES = 12 * 1024 * 1024


# STEP 2: Create the FastAPI application.
app = FastAPI(
    title="My Project | AI Assistant API",
    description=(
        "A simple AI integration service. Send text or audio to FastAPI; "
        "the server uses Groq for answers and local Whisper for transcription."
    ),
    version="1.0.0",
)


# STEP 3: Define the JSON structure expected by POST /chat.
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1500)
    history: list[dict[str, str]] = Field(default_factory=list)


# STEP 4: Keep the Groq call in one reusable function.
# Both /chat and /voice use this same function.
def generate_reply(
    message: str,
    history: list[dict[str, str]] | None = None,
) -> dict:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is missing. Add it to the server .env file.",
        )

    # Import only when an AI answer is requested. /health and /docs can
    # still load even if the Groq package has not yet been initialized.
    from groq import Groq

    messages = [
        {
            "role": "system",
            "content": (
                "You are the helpful AI assistant for My Project. "
                "Give accurate, clear and practical answers. "
                "Use simple language and keep answers focused. "
                "Reply in the language used by the user; you may use "
                "English or Roman Urdu. Do not claim to browse the web "
                "or access private files unless that capability is provided."
            ),
        }
    ]

    # Keep only the last six valid turns to limit prompt size.
    for turn in (history or [])[-6:]:
        role = turn.get("role")
        content = turn.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            messages.append({"role": role, "content": content[:1500]})

    messages.append({"role": "user", "content": message})

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.3,
            max_completion_tokens=500,
        )
    except Exception as exc:
        # Keep provider details and secrets out of the response sent to clients.
        raise HTTPException(
            status_code=502,
            detail="The AI provider request failed. Check the backend terminal and model settings.",
        ) from exc

    answer = response.choices[0].message.content or "I could not generate an answer."
    usage = getattr(response, "usage", None)

    return {
        "reply": answer,
        "model": GROQ_MODEL,
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
    }


# STEP 5: Load the local Whisper model once and reuse it.
@lru_cache(maxsize=1)
def load_whisper_model():
    from faster_whisper import WhisperModel

    return WhisperModel(
        WHISPER_MODEL,
        device="cpu",
        compute_type="int8",
    )


# Convert an uploaded audio file into text using local Whisper.
def speech_to_text(
    audio_bytes: bytes,
    suffix: str,
    language: str,
) -> tuple[str, str]:
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(audio_bytes)
            temporary_path = temp_file.name

        whisper = load_whisper_model()
        segments, info = whisper.transcribe(
            temporary_path,
            beam_size=2,
            language=None if language == "auto" else language,
        )

        # Whisper returns a generator, so iterate over it to get the transcript.
        transcript = " ".join(
            segment.text.strip() for segment in segments
        ).strip()

        return transcript, info.language

    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)


# STEP 6: GET /health - check whether the API is running.
@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "My Project | AI Assistant",
        "llm_configured": bool(os.getenv("GROQ_API_KEY")),
        "llm_model": GROQ_MODEL,
        "speech_model": f"Whisper {WHISPER_MODEL} (local CPU; loaded on first voice request)",
    }


# STEP 7: POST /chat - accept a text question and return an AI answer.
@app.post("/chat")
def chat(request: ChatRequest):
    start = perf_counter()
    result = generate_reply(request.message, request.history)
    result["elapsed_seconds"] = round(perf_counter() - start, 2)
    return result


# STEP 8: POST /voice - accept WAV/MP3 audio, transcribe, then ask the same AI.
@app.post("/voice")
def voice(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    history_json: str = Form("[]"),
):
    start = perf_counter()

    if language not in ("auto", "en", "ur"):
        raise HTTPException(
            status_code=422,
            detail="language must be auto, en, or ur",
        )

    supported_types = {
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "audio/mpeg",
        "audio/mp3",
    }
    if file.content_type not in supported_types:
        raise HTTPException(
            status_code=415,
            detail="Please send a WAV or MP3 audio file.",
        )

    audio_bytes = file.file.read(MAX_AUDIO_BYTES + 1)
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="The audio recording is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Audio is too large. Keep it below 12 MB.",
        )

    try:
        history = json.loads(history_json)
        if not isinstance(history, list) or not all(
            isinstance(item, dict) for item in history
        ):
            raise ValueError("history_json must be a list of objects")
    except (json.JSONDecodeError, ValueError):
        raise HTTPException(
            status_code=422,
            detail='history_json must be a JSON list, for example: [{"role":"user","content":"Hello"}].',
        )

    suffix = (
        ".mp3"
        if file.content_type in ("audio/mpeg", "audio/mp3")
        else ".wav"
    )

    try:
        transcript, detected_language = speech_to_text(
            audio_bytes,
            suffix,
            language,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Speech recognition failed. Check the backend terminal.",
        ) from exc

    if not transcript:
        raise HTTPException(
            status_code=422,
            detail="No speech was detected. Please try a clearer recording.",
        )

    result = generate_reply(transcript[:1500], history)
    result.update(
        {
            "transcript": transcript,
            "detected_language": detected_language,
            "speech_model": WHISPER_MODEL,
            "elapsed_seconds": round(perf_counter() - start, 2),
        }
    )
    return result