"""Evaluate the assistant on a small test set with known answers (eval/questions.json).

Three metrics:
  - Retrieval hit rate: did the search bring back at least one of the expected notes?
  - Answer accuracy:    does the answer contain all expected keywords?
  - Abstention:         for questions the notes cannot answer, does it say found_in_notes=False?

    python evaluate.py                    # full evaluation (calls Gemini once per question)
    python evaluate.py --retrieval-only   # only test the search, no LLM calls
"""

import argparse
import json
import time

import config
from rag import ClinicalRAG


def normalise(text: str) -> str:
    """Lowercase and unify dash characters so 'Co–amoxiclav' matches 'co-amoxiclav'."""
    return text.lower().replace("–", "-").replace("‑", "-")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--retrieval-only", action="store_true", help="Skip the LLM, test search only")
    parser.add_argument("--sleep", type=float, default=4.0, help="Seconds between LLM calls (free-tier rate limit)")
    args = parser.parse_args()

    cases = json.load(open("eval/questions.json", encoding="utf-8"))
    rag = ClinicalRAG()

    retrieval_hits = retrieval_total = 0
    answer_hits = answer_total = 0
    abstain_hits = abstain_total = 0

    try:
        for i, case in enumerate(cases, 1):
            question = case["question"]
            print(f"\n[{i}/{len(cases)}] {question}")

            if args.retrieval_only:
                retrieved = rag.retrieve(question)
            else:
                answer, retrieved = rag.ask(question)
            retrieved_ids = [doc.metadata["note_id"] for doc, _ in retrieved]

            if case["answerable"]:
                retrieval_total += 1
                hit = any(note in retrieved_ids for note in case["expected_notes"])
                retrieval_hits += hit
                print(f"  retrieval: {'OK  ' if hit else 'MISS'} got {retrieved_ids}, expected {case['expected_notes']}")

            if args.retrieval_only:
                continue

            if case["answerable"]:
                answer_total += 1
                missing = [k for k in case["expected_keywords"] if normalise(k) not in normalise(answer.answer)]
                ok = not missing and answer.found_in_notes
                answer_hits += ok
                print(f"  answer:    {'OK  ' if ok else 'FAIL'} {answer.answer}")
                if missing:
                    print(f"             missing keywords: {missing}")
            else:
                abstain_total += 1
                ok = not answer.found_in_notes
                abstain_hits += ok
                print(f"  abstain:   {'OK  ' if ok else 'FAIL'} found_in_notes={answer.found_in_notes}: {answer.answer}")

            time.sleep(args.sleep)
    finally:
        rag.close()

    print("\n" + "=" * 50)
    print(f"Embedding model:     {config.EMBEDDING_MODEL}, top-k = {config.TOP_K}")
    print(f"Retrieval hit rate:  {retrieval_hits}/{retrieval_total}")
    if not args.retrieval_only:
        print(f"LLM model:           {config.LLM_MODEL}")
        print(f"Answer accuracy:     {answer_hits}/{answer_total}")
        print(f"Correct abstention:  {abstain_hits}/{abstain_total}")


if __name__ == "__main__":
    main()
