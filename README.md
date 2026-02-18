# Qwen3-TTS API

OpenAI-compatible Text-to-Speech API server powered by [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS).

## Features

- **OpenAI-compatible** `/v1/audio/speech` endpoint — drop-in replacement for OpenAI TTS
- **3 generation modes**: CustomVoice (built-in speakers), VoiceDesign (describe a voice), VoiceClone (reference audio)
- **9 built-in speakers** mapped to OpenAI voice names (alloy, echo, fable, onyx, nova, shimmer) + Qwen native names
- **10 languages**: Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian
- **Instruction control**: control emotion, tone, and speaking style via the `instruct` field
- **Docker-ready** with NVIDIA GPU support

## Quick Start

### 1. Download Models

```bash
# Install huggingface-hub
pip install "huggingface-hub[cli]"

# Download default models (tokenizer + 1.7B CustomVoice)
python download_models.py

# Download all models
python download_models.py --models all

# Download specific models
python download_models.py --models tokenizer 1.7b-customvoice 1.7b-base

# Custom output directory
python download_models.py --output-dir /data/models
```

Available model keys: `tokenizer`, `1.7b-customvoice`, `1.7b-voicedesign`, `1.7b-base`, `0.6b-customvoice`, `0.6b-base`

### 2. Run the Server

#### Local (requires CUDA GPU)

```bash
pip install -e .

# Start with default CustomVoice model
python main.py

# Load all model variants
python main.py --model-variant all

# Custom host/port
python main.py --host 0.0.0.0 --port 9000

# Use local model directory
MODEL_DIR=./models python main.py
```

#### Docker

```bash
# Build and run
docker compose up --build

# Or build manually
docker build -t qwen3-tts-api .
docker run --gpus all -p 8000:8000 -v ./models:/app/models qwen3-tts-api
```

## API Usage

### OpenAI-compatible (drop-in)

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-tts",
    "input": "Hello, this is a test of the Qwen3 text to speech system.",
    "voice": "alloy"
  }' \
  --output speech.wav
```

### With Python OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

response = client.audio.speech.create(
    model="qwen3-tts",
    voice="nova",
    input="Hello world! This is Qwen3 TTS speaking.",
)
response.stream_to_file("output.wav")
```

### With Instruction Control (Qwen3-TTS extension)

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-tts",
    "input": "I cannot believe this happened!",
    "voice": "vivian",
    "language": "English",
    "instruct": "Speak with an angry and frustrated tone."
  }' \
  --output angry.wav
```

### Voice Design Mode

Generate speech with a voice described in natural language. Requires the server to be started with `--model-variant voicedesign` or `--model-variant all`.

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-tts",
    "input": "Welcome to our podcast!",
    "mode": "voicedesign",
    "language": "English",
    "instruct": "A warm, deep male voice with a calm and reassuring tone."
  }' \
  --output designed.wav
```

### Voice Clone Mode

Clone a voice from reference audio. Requires the server to be started with `--model-variant base` or `--model-variant all`.

```python
import base64
import requests

# Read and encode reference audio
with open("reference.wav", "rb") as f:
    ref_b64 = base64.b64encode(f.read()).decode()

resp = requests.post("http://localhost:8000/v1/audio/speech", json={
    "model": "qwen3-tts",
    "input": "This is my cloned voice speaking new text.",
    "mode": "clone",
    "language": "English",
    "ref_audio_base64": ref_b64,
    "ref_text": "The transcript of the reference audio goes here.",
})

with open("cloned.wav", "wb") as f:
    f.write(resp.content)
```

## API Reference

### `POST /v1/audio/speech`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `model` | string | `"qwen3-tts"` | Model identifier (ignored, for compatibility) |
| `input` | string | *required* | Text to synthesize |
| `voice` | string | `"alloy"` | Voice name (see table below) |
| `response_format` | string | `"wav"` | Output format: `wav`, `flac`, `opus`, `pcm`, `mp3`, `aac` |
| `speed` | float | `1.0` | Reserved for compatibility (not yet implemented) |
| `language` | string | `null` | Language hint: `Chinese`, `English`, `Japanese`, `Auto`, etc. |
| `instruct` | string | `null` | Style/emotion instruction (CustomVoice & VoiceDesign) |
| `mode` | string | `null` | Generation mode: `customvoice`, `voicedesign`, `clone` |
| `ref_audio_base64` | string | `null` | Base64 reference audio (clone mode only) |
| `ref_text` | string | `null` | Reference audio transcript (clone mode only) |

### Voice Names

| OpenAI Name | Qwen Speaker | Description |
|-------------|-------------|-------------|
| `alloy` | Ryan | Dynamic male, strong rhythmic drive |
| `echo` | Aiden | Sunny American male, clear midrange |
| `fable` | Dylan | Youthful Beijing male, natural timbre |
| `onyx` | Uncle_Fu | Seasoned male, low mellow timbre |
| `nova` | Vivian | Bright, slightly edgy young female |
| `shimmer` | Serena | Warm, gentle young female |

Additional Qwen speakers: `Eric`, `Ono_Anna`, `Sohee` (use native names directly).

### Other Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /v1/models` | List loaded models |
| `GET /v1/audio/voices` | List available voices |
| `GET /health` | Health check |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_DIR` | `""` | Directory containing downloaded models |
| `MODEL_SIZE` | `1.7B` | Model size: `1.7B` or `0.6B` |
| `DEVICE` | `cuda:0` | PyTorch device |

## Requirements

- NVIDIA GPU with CUDA support (minimum ~4GB VRAM for 0.6B, ~8GB for 1.7B)
- Python 3.12+
- CUDA 12.x

## License

Apache-2.0 (same as Qwen3-TTS)
