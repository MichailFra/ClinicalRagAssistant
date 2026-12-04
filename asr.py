"""Optional: speech recognition with Whisper (Hugging Face), so questions can be spoken."""

import torch
from transformers import pipeline

import config


def transcribe(audio_path: str, translate: bool = False) -> str:
    """Turn a short audio question (wav, mp3, m4a...) into text. Needs ffmpeg (preinstalled on Colab).

    Whisper detects the spoken language by itself. With translate=True it outputs
    English text whatever language was spoken (e.g. a German question), which suits
    the English-only embedding model used for retrieval.
    """
    asr = pipeline(
        "automatic-speech-recognition",
        model=config.WHISPER_MODEL,
        device=0 if torch.cuda.is_available() else -1,  # GPU if available, else CPU
    )
    task = "translate" if translate else "transcribe"
    # Whisper handles up to 30 seconds at a time, which is plenty for a question.
    return asr(audio_path, generate_kwargs={"task": task})["text"].strip()
