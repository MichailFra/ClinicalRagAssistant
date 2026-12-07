# Clinical Document RAG Q&A Assistant

Ask questions about a patient's clinical notes, typed or spoken, and get a short answer with the exact sources it came from.

It is a small end-to-end example of using an LLM carefully with medical records: the answer must come from the notes, cite them, and say clearly when the information isn't there.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MichailFra/ClinicalRagAssistant/blob/main/run_on_colab.ipynb)

**Built with:** LangChain · Hugging Face · Qdrant · Pydantic · Whisper · Gemini

> All notes in `data/notes/` are **synthetic**, written for this project. No real patient data is used.

## Example

```
Question: What medications is patient P-1001 currently taking?

Answer: Patient P-1001 is currently taking aspirin 100 mg, atorvastatin 40 mg, ramipril 10 mg,
metformin 1000 mg twice daily, nitroglycerin as needed, and newly added bisoprolol 2.5 mg once daily.
Found in notes: True   Confidence: high
  - note_002: "Medications: aspirin 100 mg, atorvastatin 40 mg, ramipril 10 mg, metformin 1000 mg ..."
  - note_002: "Add bisoprolol 2.5 mg once daily."
```

If the notes don't contain the answer, it says so instead of guessing:

```
Question: What is the blood type of patient P-1003?
Answer: The provided notes do not contain information regarding the blood type of patient P-1003.
Found in notes: False
```

## How it works

This is a **RAG** (retrieval-augmented generation) system: first find the relevant parts of the notes, then let the LLM answer only from them.

```mermaid
flowchart LR
    A[Clinical notes] --> B[Split into chunks<br/>LangChain]
    B --> C[Embeddings<br/>Hugging Face]
    C --> D[(Qdrant)]
    Q[Question<br/>typed or voice with Whisper] --> E[Find closest chunks]
    D --> E
    E --> F[Answer from chunks only<br/>Gemini]
    F --> G[Check format<br/>Pydantic]
    G --> H[Answer + sources]
```

1. **Split:** each note is cut into small chunks (LangChain). Every chunk keeps its header, so it always knows which patient and date it belongs to.
2. **Embed:** a Hugging Face model turns each chunk into a vector. Texts with similar meaning get similar vectors.
3. **Search:** the question is turned into a vector too, and Qdrant returns the 4 closest chunks. If the question names a patient (e.g. `P-1001`), only that patient's notes are searched.
4. **Answer:** Gemini gets the question and those chunks, with rules: answer only from the notes, cite them, and say when the answer isn't there.
5. **Check:** Pydantic makes sure the answer has a fixed shape (answer, sources, confidence, found in notes), so broken output is caught.
6. **Voice (optional):** Whisper turns a spoken question into text. With `--translate`, a question asked in German is turned into English first.

## Results

17 test questions with known answers (`eval/questions.json`), including 2 that the notes can't answer:

| What was checked | Result |
|---|---|
| Search found the right note | 15/15 |
| Answer contained the right facts | 15/15 |
| Said "not in the notes" when it should | 2/2 |

The test set is small and the notes are short, so this shows the system works end to end, not how it would do on real hospital records.

## Problems found and fixed

- **Missing medication.** At first the answer above left out bisoprolol. The note's medication list was written before the visit, and the new drug only appeared in the Plan section. The model quoted the list correctly but the answer was still incomplete. Fixed with a prompt rule to also apply changes from the Plan and from later notes. A correct citation doesn't guarantee a correct answer, which is why the project has a test set.
- **Patient ID from voice.** Whisper wrote "P1001" without the dash, so the patient filter didn't work. Fixed by accepting `P1001`, `P 1001` and `P-1001`.

## Run it

**Easiest:** click **Open in Colab** above and run all cells. You only need a free Gemini API key from Google AI Studio, added in Colab's 🔑 Secrets as `GOOGLE_API_KEY`.

**On your own computer:**

```bash
pip install -r requirements.txt
export GOOGLE_API_KEY=your-key
python main.py ingest                                    # build the database once
python main.py ask "Does patient P-1004 have any drug allergies?" --show-chunks
python main.py ask --audio examples/question_en.mp3      # voice (needs ffmpeg)
python main.py ask --audio examples/question_de.mp3 --translate
python evaluate.py                                       # run the test set
```

## Files

| File | What it does |
|---|---|
| `ingest.py` | Splits the notes, creates embeddings, stores them in Qdrant |
| `rag.py` | Searches Qdrant and asks Gemini |
| `schemas.py` | The answer format (Pydantic) |
| `asr.py` | Voice to text (Whisper) |
| `main.py` | Command-line commands |
| `evaluate.py` | Runs the test questions |
| `config.py` | All settings in one place |
| `data/notes/` | 8 synthetic notes for 5 patients |

## Limitations

- The patient filter only works when the question includes a patient ID.
- The embedding model works best in English and isn't trained on medical text. A medical or multilingual model could improve search.
- The test checks for keywords, so it can miss correct answers that are worded differently.

## Next steps

- Grow the test set with more notes and more types of questions.
- Try a medical or multilingual embedding model, so German questions can be searched directly without translation.
- Explore privacy-preserving training (e.g. federated learning), so models could learn from hospital data without the data leaving the hospital.
