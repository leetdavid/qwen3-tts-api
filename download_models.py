#!/usr/bin/env python3
"""Download Qwen3-TTS model weights from Hugging Face."""

import argparse
import sys

from huggingface_hub import snapshot_download

MODELS = {
    "tokenizer": "Qwen/Qwen3-TTS-Tokenizer-12Hz",
    "1.7b-customvoice": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "1.7b-voicedesign": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    "1.7b-base": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "0.6b-customvoice": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    "0.6b-base": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
}

DEFAULT_MODELS = ["tokenizer", "1.7b-customvoice"]


def download(model_keys: list[str], output_dir: str) -> None:
    for key in model_keys:
        repo_id = MODELS[key]
        local_dir = f"{output_dir}/{repo_id.split('/')[-1]}"
        print(f"Downloading {repo_id} -> {local_dir} ...")
        snapshot_download(repo_id=repo_id, local_dir=local_dir)
        print(f"  Done: {local_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Qwen3-TTS models from Hugging Face"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()) + ["all"],
        default=DEFAULT_MODELS,
        help=f"Models to download (default: {DEFAULT_MODELS}). Use 'all' for every model.",
    )
    parser.add_argument(
        "--output-dir",
        default="./models",
        help="Base directory to store downloaded models (default: ./models)",
    )
    args = parser.parse_args()

    if "all" in args.models:
        model_keys = list(MODELS.keys())
    else:
        # Always include the tokenizer - it's required by all models
        model_keys = list(dict.fromkeys(["tokenizer"] + args.models))

    print(f"Models to download: {model_keys}")
    print(f"Output directory:   {args.output_dir}\n")

    try:
        download(model_keys, args.output_dir)
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)

    print("\nAll downloads complete.")


if __name__ == "__main__":
    main()
