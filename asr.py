"""Optional: speech recognition with Whisper (Hugging Face), so questions can be spoken."""

import torch
from transformers import pipeline

import config


def transcribe(audio_path: str) -> str:
    """Turn an audio file (wav, mp3, m4a...) into text. Needs ffmpeg (preinstalled on Colab)."""
    asr = pipeline(
        "automatic-speech-recognition",
        model=config.WHISPER_MODEL,
        device=0 if torch.cuda.is_available() else -1,  # GPU if available, else CPU
        chunk_length_s=30,  # handles recordings longer than 30 seconds
    )
    return asr(audio_path)["text"].strip()
