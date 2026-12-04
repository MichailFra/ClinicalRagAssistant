"""Step 1 of RAG: load notes -> split into chunks -> embed -> store in Qdrant."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the Hugging Face embedding model (downloaded once, then cached)."""
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)


def load_notes(notes_dir: str) -> list[Document]:
    """Read each .txt note. The header lines ("Patient: P-1001") become metadata."""
    docs = []
    for path in sorted(Path(notes_dir).glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        header, _, body = text.partition("\n\n")  # header ends at the first blank line

        metadata = {}
        for line in header.splitlines():
            key, _, value = line.partition(":")
            metadata[key.strip().lower().replace(" ", "_")] = value.strip()

        docs.append(Document(page_content=body, metadata={**metadata, "header": header}))
    return docs


def split_notes(docs: list[Document]) -> list[Document]:
    """Split long notes into chunks.

    Each chunk gets the note's header added back on top. Otherwise a chunk from
    the middle of a note would lose which patient and date it belongs to.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = []
    for doc in docs:
        for piece in splitter.split_text(doc.page_content):
            chunks.append(
                Document(page_content=f"{doc.metadata['header']}\n\n{piece}", metadata=doc.metadata)
            )
    return chunks


def build_vectorstore() -> QdrantVectorStore:
    docs = load_notes(config.NOTES_DIR)
    chunks = split_notes(docs)
    print(f"Loaded {len(docs)} notes, split into {len(chunks)} chunks.")

    # Embeds every chunk and stores vector + text + metadata in Qdrant on disk.
    # force_recreate wipes the old collection, so re-running ingest never duplicates data.
    store = QdrantVectorStore.from_documents(
        chunks,
        embedding=get_embeddings(),
        path=config.QDRANT_PATH,
        collection_name=config.COLLECTION_NAME,
        force_recreate=True,
    )
    print(f"Stored in Qdrant at '{config.QDRANT_PATH}'.")
    return store
