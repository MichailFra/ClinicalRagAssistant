# Clinical Notes Q&A Assistant

A retrieval-augmented generation (RAG) assistant that answers questions about patients' clinical notes, cites the notes it used, and returns validated structured output. Questions can be typed or spoken.

**Stack:** LangChain · Hugging Face (sentence-transformers, Whisper) · Qdrant · Pydantic · Gemini

> All clinical notes in `data/notes/` are **synthetic** and written for this project. No real patient data is used.

## How it works

```
INGEST (once)
notes (.txt) → parse header into metadata → split into chunks → embed (Hugging Face) → store in Qdrant

ASK (per question)
question (text, or audio → Whisper) → embed → Qdrant similarity search (top 4 chunks)
         → prompt with chunks + question → Gemini → ClinicalAnswer (Pydantic) → answer + cited sources
```

1. **Loading and chunking:** each note's header (patient ID, date, department) becomes metadata. Notes are split into ~500-character chunks, and the header is added back to every chunk so no chunk loses which patient it belongs to.
2. **Embeddings:** `all-MiniLM-L6-v2` turns each chunk into a 384-dimensional vector. Texts with similar meaning get similar vectors.
3. **Vector database:** Qdrant stores the vectors with their text and metadata, and finds the chunks closest to the question's vector (cosine similarity). If the question names a patient (e.g. `P-1001`), a metadata filter restricts the search to that patient's notes, so similar notes from other patients can't leak into the answer.
4. **Generation:** only the retrieved chunks are given to the LLM, with instructions to answer from them alone, cite note IDs, and treat the most recent note as current when notes disagree. This grounds the answer and reduces hallucination.
5. **Structured output:** the LLM must return a `ClinicalAnswer` (answer, sources with quotes, confidence, `found_in_notes`). Pydantic validates it, so malformed output is caught instead of passed on.
6. **Speech (optional):** Whisper transcribes a spoken question, which then goes through the same pipeline. With `--translate`, a question spoken in another language (e.g. German) is translated to English by Whisper, so it matches the English notes. Patient IDs are recognised in any spoken form Whisper produces (`P1001`, `P 1001`, `P-1001`).

## Project structure

| File | Role |
|---|---|
| `config.py` | All settings (models, chunk size, top-k, paths) |
| `schemas.py` | Pydantic models for the structured answer |
| `ingest.py` | Load → chunk → embed → store in Qdrant |
| `rag.py` | Retrieve → prompt → LLM → structured answer |
| `asr.py` | Whisper speech recognition |
| `main.py` | Command-line entry point |
| `run_on_colab.ipynb` | Runs everything on Google Colab |
| `data/notes/` | 8 synthetic notes for 5 patients |

## Run it

**On Google Colab (recommended):** open `run_on_colab.ipynb` in Colab and run the cells in order.

**Locally:**

```bash
pip install -r requirements.txt
export GOOGLE_API_KEY=your-key   # free key from Google AI Studio
python main.py ingest
python main.py ask "What medications is patient P-1001 currently taking?" --show-chunks
python main.py ask --audio question.wav   # needs ffmpeg
python main.py ask --audio frage.mp3 --translate   # German (or other) speech -> English
```

## Example output

_(To add after running: paste 2-3 real questions and answers here, including one the notes cannot answer.)_

## Limitations and next steps

- The patient filter only works when the question contains a patient ID. Questions without one search all notes.
- The general-purpose embedding model is English-only and not trained on medical text. A biomedical or multilingual embedding model could improve retrieval. For now, spoken questions in other languages should use `--translate`.
- If you change `EMBEDDING_MODEL`, re-run `ingest`: vectors from different models can't be compared.
- No evaluation set yet. Next step: a set of questions with known answers to measure retrieval accuracy and answer correctness.
