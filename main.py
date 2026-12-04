"""Command-line entry point.

    python main.py ingest                      # build the vector database
    python main.py ask "What is P-1001 taking for angina?"
    python main.py ask --audio question.wav    # spoken question (Whisper)
    python main.py ask --audio frage.mp3 --translate   # spoken in German (or any language)
"""

import argparse


def run_ingest():
    from ingest import build_vectorstore

    store = build_vectorstore()
    store.client.close()


def run_ask(question: str | None, audio: str | None, translate: bool, show_chunks: bool):
    from rag import ClinicalRAG

    if audio:
        from asr import transcribe

        question = transcribe(audio, translate=translate)
        print(f"Transcribed question: {question}\n")
    if not question:
        raise SystemExit("Give a question or --audio FILE.")

    rag = ClinicalRAG()
    try:
        answer, retrieved = rag.ask(question)
    finally:
        rag.close()

    if show_chunks:
        print("Retrieved chunks (higher score = more similar):")
        for doc, score in retrieved:
            print(f"  {score:.3f}  {doc.metadata['note_id']}  ({doc.metadata['patient']})")
        print()

    print(f"Answer: {answer.answer}")
    print(f"Found in notes: {answer.found_in_notes}   Confidence: {answer.confidence}")
    for src in answer.sources:
        print(f'  - {src.note_id}: "{src.quote}"')


def main():
    parser = argparse.ArgumentParser(description="Clinical notes Q&A assistant (RAG)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Load notes, embed them and store them in Qdrant")

    ask = sub.add_parser("ask", help="Ask a question about the notes")
    ask.add_argument("question", nargs="?", help="Question text")
    ask.add_argument("--audio", help="Audio file with a spoken question")
    ask.add_argument(
        "--translate",
        action="store_true",
        help="With --audio: translate the spoken question to English (e.g. for German speech)",
    )
    ask.add_argument("--show-chunks", action="store_true", help="Print the retrieved chunks")

    args = parser.parse_args()
    if args.command == "ingest":
        run_ingest()
    else:
        run_ask(args.question, args.audio, args.translate, args.show_chunks)


if __name__ == "__main__":
    main()
