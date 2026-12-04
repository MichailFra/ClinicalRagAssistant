"""All settings in one place. Each can be overridden with an environment variable."""

import os

# Where the clinical notes live (plain .txt files).
NOTES_DIR = os.getenv("NOTES_DIR", "data/notes")

# Where Qdrant stores the vectors on disk. On Colab, point this at Google Drive
# (e.g. /content/drive/MyDrive/qdrant_db) so the database survives session resets.
QDRANT_PATH = os.getenv("QDRANT_PATH", "qdrant_db")
COLLECTION_NAME = "clinical_notes"

# Hugging Face embedding model: turns text into a 384-number vector.
# Small and fast, runs fine on CPU.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Chunking: notes are split into pieces of about this many characters.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# How many chunks to retrieve for each question.
TOP_K = 4

# LLM (Gemini). Needs GOOGLE_API_KEY in the environment.
# If this model name is retired, set GEMINI_MODEL to a current one from Google AI Studio.
LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Hugging Face speech recognition model. Use openai/whisper-base or -tiny if too slow.
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "openai/whisper-small")
