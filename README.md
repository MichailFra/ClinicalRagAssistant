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
| `evaluate.py` | Runs the test set and reports the metrics |
| `run_on_colab.ipynb` | Runs everything on Google Colab |
| `data/notes/` | 8 synthetic notes for 5 patients |
| `eval/questions.json` | 17 test questions with expected notes and answers |
| `examples/` | Example spoken questions (English and German) |

## Run it

**On Google Colab (recommended):** open `run_on_colab.ipynb` in Colab and run the cells in order.

**Locally:**

```bash
pip install -r requirements.txt
export GOOGLE_API_KEY=your-key   # free key from Google AI Studio
python main.py ingest
python main.py ask "What medications is patient P-1001 currently taking?" --show-chunks
python main.py ask --audio examples/question_en.mp3            # needs ffmpeg
python main.py ask --audio examples/question_de.mp3 --translate
python evaluate.py
```

## Example output

Spoken question (`examples/question_en.mp3`):

```
Transcribed question: What medication is patient P1001 currently taking?

Answer: Patient P-1001 is currently taking aspirin 100 mg, atorvastatin 40 mg, ramipril 10 mg,
metformin 1000 mg twice daily, sublingual nitroglycerin as needed, and bisoprolol 2.5 mg once daily
(which was added in the plan of note_002).
Found in notes: True   Confidence: high
  - note_002: "Medications: aspirin 100 mg, atorvastatin 40 mg, ramipril 10 mg, metformin 1000 mg twice daily, nitroglycerin as needed."
  - note_002: "Plan: - Add bisoprolol 2.5 mg once daily."
```

Spoken question in German with `--translate` (`examples/question_de.mp3`):

```
Transcribed question: Which medicines do patients take P1001?

Answer: Patient P-1001 is currently taking aspirin 100 mg, atorvastatin 40 mg, ramipril 10 mg,
metformin 1000 mg twice daily, sublingual nitroglycerin as needed, and has newly added bisoprolol 2.5 mg once daily.
```

A question the notes cannot answer:

```
Question: What is the blood type of patient P-1003?
Answer: The provided notes do not contain information regarding the blood type of patient P-1003.
Found in notes: False
```

## Issues found while testing

- **Outdated medication list.** The first version answered the question above without bisoprolol: the note's "Medications" line lists drugs before the visit, and bisoprolol is only added in the Plan section. The model copied the list and cited it correctly, but the answer was still incomplete. Fixed with a prompt rule to apply Plan-section changes and later notes. A correct citation does not guarantee a correct answer, which is why the project has an evaluation set.
- **Patient ID format from speech.** Whisper transcribed "P1001" without the dash, so the patient filter did not apply and a chunk from another patient was retrieved. Fixed by accepting `P1001`, `P 1001` and `P-1001`.

## Evaluation

`evaluate.py` runs 17 questions with known answers from `eval/questions.json`, including questions without a patient ID and 2 questions the notes cannot answer.

| Metric | Meaning | Result |
|---|---|---|
| Retrieval hit rate | The search returned at least one expected note | 15/15 |
| Answer accuracy | The answer contains all expected facts | 15/15 |
| Correct abstention | Says "not in the notes" when the answer is not there | 2/2 |

Run with `all-MiniLM-L6-v2` (top-k = 4) and `gemini-3.5-flash-lite`. The test set is small and the notes are short, so these scores show the pipeline works end to end, not that it would perform this well on real clinical records.

## Limitations and next steps

- The patient filter only works when the question contains a patient ID. Questions without one search all notes.
- The general-purpose embedding model is English-only and not trained on medical text. A biomedical or multilingual embedding model could improve retrieval. For now, spoken questions in other languages should use `--translate`.
- If you change `EMBEDDING_MODEL`, re-run `ingest`: vectors from different models can't be compared.
- The test set is small (17 questions on 8 notes). Keyword matching is a simple check: it can miss correct answers phrased differently.
