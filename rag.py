"""Step 2 of RAG: question -> find similar chunks in Qdrant -> LLM answers from them."""

import re

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

import config
from ingest import get_embeddings
from schemas import ClinicalAnswer

SYSTEM_PROMPT = """You are an assistant that answers questions about patients' clinical notes.

Rules:
- Use ONLY the notes in the context. Do not use outside medical knowledge to add facts.
- Cite the note_id of every note you used, with a short exact quote.
- If the notes do not contain the answer, set found_in_notes to false and say so in the answer.
- If notes disagree (e.g. a dose was changed), the note with the latest date is the current one.
- A medication list can be out of date within the same note: also apply changes from the Plan
  section (drugs started, added, stopped or changed) and from later notes.
- Be concise and precise with drug names, doses and dates."""

# Patient IDs are stored as P-1001. Questions (especially from Whisper) may write
# them as P1001, P 1001 or p-1001, so all of these are accepted and normalised.
PATIENT_ID = re.compile(r"\bP[\s-]?(\d{4})\b", re.IGNORECASE)

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


def load_vectorstore() -> QdrantVectorStore:
    """Open the Qdrant collection that ingest.py created."""
    return QdrantVectorStore.from_existing_collection(
        embedding=get_embeddings(),
        path=config.QDRANT_PATH,
        collection_name=config.COLLECTION_NAME,
    )


def format_context(docs: list[Document]) -> str:
    """Label each chunk with its note ID so the LLM can cite it."""
    return "\n\n---\n\n".join(f"[{d.metadata['note_id']}]\n{d.page_content}" for d in docs)


class ClinicalRAG:
    def __init__(self):
        self.store = load_vectorstore()
        # No temperature setting: current Gemini models use fixed sampling and ignore it.
        llm = ChatGoogleGenerativeAI(model=config.LLM_MODEL)
        # with_structured_output makes the LLM return a ClinicalAnswer object
        # (validated by Pydantic) instead of free text.
        self.chain = PROMPT | llm.with_structured_output(ClinicalAnswer)

    def retrieve(self, question: str) -> list[tuple[Document, float]]:
        """Embed the question and return the TOP_K most similar chunks with their scores.

        If the question names a patient (e.g. P-1001), only that patient's chunks are
        searched. Similarity alone could otherwise return another patient's notes.
        """
        patient_filter = None
        match = PATIENT_ID.search(question)
        if match:
            patient_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.patient",  # LangChain stores metadata under "metadata"
                        match=models.MatchValue(value=f"P-{match.group(1)}"),
                    )
                ]
            )
        return self.store.similarity_search_with_score(
            question, k=config.TOP_K, filter=patient_filter
        )

    def close(self):
        """Release the local Qdrant database (avoids a lock or warning on exit)."""
        self.store.client.close()

    def ask(self, question: str) -> tuple[ClinicalAnswer, list[tuple[Document, float]]]:
        retrieved = self.retrieve(question)
        context = format_context([doc for doc, _ in retrieved])
        answer = self.chain.invoke({"context": context, "question": question})
        return answer, retrieved
