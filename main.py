"""
Qwen3-TTS API Server — OpenAI-compatible /v1/audio/speech endpoint.

Supports:
  - CustomVoice generation (built-in speakers + optional instruction control)
  - VoiceDesign generation (natural-language voice description)
  - VoiceClone generation via reference audio (base model)

Run:
  python main.py                        # defaults
  python main.py --model-variant all    # load all 3 model types
  MODEL_DIR=./models python main.py     # custom model directory
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from enum import Enum
from typing import Optional

import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from qwen_tts import Qwen3TTSModel

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("qwen3-tts-api")

# ---------------------------------------------------------------------------
# Global model registry — filled during lifespan startup
# ---------------------------------------------------------------------------
_models: dict[str, Qwen3TTSModel] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Map of OpenAI voice names -> (Qwen speaker name, language hint)
VOICE_MAP: dict[str, str] = {
    # OpenAI default voices mapped to Qwen speakers
    "alloy": "Ryan",
    "echo": "Aiden",
    "fable": "Dylan",
    "onyx": "Uncle_Fu",
    "nova": "Vivian",
    "shimmer": "Serena",
    # Qwen native speaker names (pass-through)
    "vivian": "Vivian",
    "serena": "Serena",
    "uncle_fu": "Uncle_Fu",
    "dylan": "Dylan",
    "eric": "Eric",
    "ryan": "Ryan",
    "aiden": "Aiden",
    "ono_anna": "Ono_Anna",
    "sohee": "Sohee",
}

SUPPORTED_FORMATS = {"mp3", "wav", "flac", "opus", "aac", "pcm"}


class ModelVariant(str, Enum):
    customvoice = "customvoice"
    voicedesign = "voicedesign"
    base = "base"
    all = "all"


def _resolve_model_path(variant: str) -> str:
    """Resolve HF repo id or local path for a model variant."""
    model_dir = os.environ.get("MODEL_DIR", "")
    size = os.environ.get("MODEL_SIZE", "1.7B")

    name_map = {
        "customvoice": f"Qwen3-TTS-12Hz-{size}-CustomVoice",
        "voicedesign": f"Qwen3-TTS-12Hz-{size}-VoiceDesign",
        "base": f"Qwen3-TTS-12Hz-{size}-Base",
    }

    name = name_map[variant]

    # If MODEL_DIR is set and contains the model folder, use local path
    if model_dir:
        local = os.path.join(model_dir, name)
        if os.path.isdir(local):
            logger.info("Using local model: %s", local)
            return local

    # Otherwise use HF repo id (will auto-download)
    repo_id = f"Qwen/{name}"
    logger.info("Using HF repo: %s", repo_id)
    return repo_id


def _load_model(variant: str) -> Qwen3TTSModel:
    path = _resolve_model_path(variant)
    device = os.environ.get("DEVICE", "cuda:0")
    dtype = torch.bfloat16

    attn = "flash_attention_2"
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        attn = "sdpa"
        logger.warning("flash-attn not installed, falling back to SDPA attention")

    logger.info(
        "Loading %s model from %s (device=%s, dtype=%s, attn=%s)",
        variant,
        path,
        device,
        dtype,
        attn,
    )
    model = Qwen3TTSModel.from_pretrained(
        path,
        device_map=device,
        dtype=dtype,
        attn_implementation=attn,
    )
    logger.info("Model %s loaded successfully", variant)
    return model


def _wav_to_format(wav_data, sample_rate: int, fmt: str) -> tuple[bytes, str]:
    """Convert raw numpy audio to the requested format. Returns (bytes, content_type)."""
    if fmt == "pcm":
        # 16-bit signed little-endian PCM
        pcm = (wav_data * 32767).astype("int16")
        return pcm.tobytes(), "audio/pcm"

    if fmt == "wav":
        buf = io.BytesIO()
        sf.write(buf, wav_data, sample_rate, format="WAV", subtype="PCM_16")
        buf.seek(0)
        return buf.read(), "audio/wav"

    if fmt == "flac":
        buf = io.BytesIO()
        sf.write(buf, wav_data, sample_rate, format="FLAC")
        buf.seek(0)
        return buf.read(), "audio/flac"

    if fmt == "opus":
        buf = io.BytesIO()
        sf.write(buf, wav_data, sample_rate, format="OGG", subtype="OPUS")
        buf.seek(0)
        return buf.read(), "audio/ogg"

    if fmt in ("mp3", "aac"):
        # soundfile doesn't support mp3/aac natively; return wav as fallback
        buf = io.BytesIO()
        sf.write(buf, wav_data, sample_rate, format="WAV", subtype="PCM_16")
        buf.seek(0)
        return buf.read(), "audio/wav"

    # Default to wav
    buf = io.BytesIO()
    sf.write(buf, wav_data, sample_rate, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.read(), "audio/wav"


# ---------------------------------------------------------------------------
# Pydantic models — OpenAI /v1/audio/speech compatible
# ---------------------------------------------------------------------------


class SpeechRequest(BaseModel):
    """OpenAI-compatible speech request with Qwen3-TTS extensions."""

    model: str = "qwen3-tts"
    input: str = Field(..., description="The text to generate audio for.")
    voice: str = Field(
        default="alloy", description="Voice name (OpenAI or Qwen speaker name)."
    )
    response_format: str = Field(
        default="wav", description="Audio format: wav, mp3, flac, opus, aac, pcm."
    )
    speed: float = Field(
        default=1.0, description="Speed factor (currently unused, reserved for compat)."
    )

    # --- Qwen3-TTS extensions ---
    language: Optional[str] = Field(
        default=None, description="Language hint: Chinese, English, Auto, etc."
    )
    instruct: Optional[str] = Field(
        default=None, description="Instruction for style/emotion control."
    )
    mode: Optional[str] = Field(
        default=None,
        description="Generation mode: 'customvoice' (default), 'voicedesign', or 'clone'.",
    )
    ref_audio_base64: Optional[str] = Field(
        default=None, description="Base64-encoded reference audio for voice cloning."
    )
    ref_text: Optional[str] = Field(
        default=None, description="Transcript of the reference audio for cloning."
    )


# ---------------------------------------------------------------------------
# App lifespan — model loading
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qwen3-TTS OpenAI-compatible API server"
    )
    parser.add_argument(
        "--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="Bind port (default: 8000)"
    )
    parser.add_argument(
        "--model-variant",
        type=str,
        default="customvoice",
        choices=["customvoice", "voicedesign", "base", "all"],
        help="Which model variant(s) to load (default: customvoice)",
    )
    return parser.parse_args()


_cli_args: argparse.Namespace | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _cli_args
    if _cli_args is None:
        _cli_args = _parse_args()

    variants: list[str] = []
    if _cli_args.model_variant == "all":
        variants = ["customvoice", "voicedesign", "base"]
    else:
        variants = [_cli_args.model_variant]

    for v in variants:
        _models[v] = _load_model(v)

    logger.info("Loaded model variants: %s", list(_models.keys()))
    yield
    _models.clear()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Qwen3-TTS API",
    description="OpenAI-compatible Text-to-Speech API powered by Qwen3-TTS",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)."""
    models = []
    for variant in _models:
        models.append(
            {
                "id": f"qwen3-tts-{variant}",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "qwen",
            }
        )
    return {"object": "list", "data": models}


@app.get("/v1/audio/voices")
async def list_voices():
    """List available voices."""
    voices = []
    for alias, speaker in VOICE_MAP.items():
        voices.append({"name": alias, "qwen_speaker": speaker})
    return {"voices": voices}


@app.get("/health")
async def health():
    return {"status": "ok", "models_loaded": list(_models.keys())}


@app.post("/v1/audio/speech")
async def create_speech(req: SpeechRequest):
    """Generate speech from text — OpenAI-compatible endpoint."""

    # Validate format
    fmt = req.response_format.lower()
    if fmt not in SUPPORTED_FORMATS:
        raise HTTPException(
            400, f"Unsupported format '{fmt}'. Supported: {SUPPORTED_FORMATS}"
        )

    # Determine generation mode
    mode = (req.mode or "customvoice").lower()
    if mode == "clone" and "base" not in _models:
        raise HTTPException(
            400, "Voice cloning requires the 'base' model variant to be loaded."
        )
    if mode == "voicedesign" and "voicedesign" not in _models:
        raise HTTPException(
            400, "Voice design requires the 'voicedesign' model variant to be loaded."
        )
    if mode == "customvoice" and "customvoice" not in _models:
        # Fall back to whatever is loaded
        if "voicedesign" in _models:
            mode = "voicedesign"
        elif "base" in _models:
            raise HTTPException(
                400, "CustomVoice model not loaded. Use mode='clone' with base model."
            )
        else:
            raise HTTPException(500, "No models loaded.")

    language = req.language or "Auto"

    try:
        if mode == "customvoice":
            speaker = VOICE_MAP.get(req.voice.lower(), req.voice)
            kwargs: dict = {
                "text": req.input,
                "language": language,
                "speaker": speaker,
            }
            if req.instruct:
                kwargs["instruct"] = req.instruct
            wavs, sr = _models["customvoice"].generate_custom_voice(**kwargs)

        elif mode == "voicedesign":
            instruct = req.instruct or "A warm, natural speaking voice."
            wavs, sr = _models["voicedesign"].generate_voice_design(
                text=req.input,
                language=language,
                instruct=instruct,
            )

        elif mode == "clone":
            if not req.ref_audio_base64:
                raise HTTPException(
                    400, "Voice cloning requires 'ref_audio_base64' field."
                )
            # Decode reference audio
            ref_bytes = base64.b64decode(req.ref_audio_base64)
            ref_buf = io.BytesIO(ref_bytes)
            ref_wav, ref_sr = sf.read(ref_buf)
            ref_audio = (ref_wav, ref_sr)

            wavs, sr = _models["base"].generate_voice_clone(
                text=req.input,
                language=language,
                ref_audio=ref_audio,
                ref_text=req.ref_text or "",
            )
        else:
            raise HTTPException(
                400,
                f"Unknown mode '{mode}'. Use 'customvoice', 'voicedesign', or 'clone'.",
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Generation failed")
        raise HTTPException(500, f"Generation error: {e}")

    # Convert to requested format
    audio_bytes, content_type = _wav_to_format(wavs[0], sr, fmt)

    return Response(
        content=audio_bytes,
        media_type=content_type,
        headers={
            "Content-Disposition": f'attachment; filename="speech.{fmt}"',
        },
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    global _cli_args
    _cli_args = _parse_args()
    uvicorn.run(
        "main:app",
        host=_cli_args.host,
        port=_cli_args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
