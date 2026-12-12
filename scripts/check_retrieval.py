"""Retrieval check before generation: does the retrieved context share content words with the gold answers?

Usage:  python scripts/check_retrieval.py [--n 200] [--examples 5]
Needs the train and dev jsonl, the image index (build_image_index.py --splits train dev) and, for the Wikipedia
line, index/wiki_kb.jsonl (build_wiki_kb.py). CPU only, seconds.
overlap = share of the gold answer's content words that the retrieved text also has. A source that does not beat
question-only retrieval here is unlikely to help the generation. The Wikipedia text is longer (2 summaries), so its
overlap is higher by construction: compare it across runs, not with the train neighbours.
"""

import argparse

from mmcqa.common.data import load_split
from mmcqa.t2_text.fewshot import train_retriever, words
from mmcqa.t2_text.knowledge import knowledge_retriever
from mmcqa.t2_text.prompts import N_EXAMPLES, N_FACTS
from mmcqa.t2_text.rag import rag_retriever


def overlap(retrieved: str, gold: str) -> float:
    """Share of the gold answer's content words that also occur in the retrieved text."""
    gold_words = set(words(gold))
    return len(gold_words & set(words(retrieved))) / max(len(gold_words), 1)


def retrieved_texts(row: dict) -> dict[str, str]:
    """Top-1 train answer by question (fewshot_v1) and by image + question (rag_v1), and the Wikipedia block."""
    by_text = train_retriever().nearest(row["question"], 1)
    by_image = rag_retriever().nearest(row["id"], row["question"], 1)
    wiki = knowledge_retriever().nearest(row["id"], N_FACTS)
    return {
        "question only (fewshot_v1)": by_text[0]["answer"] if by_text else "",
        "image + question (rag_v1)": by_image[0]["answer"],
        "Wikipedia (rag_wiki_v1)": " ".join(f"{e['title']} {e['summary']}" for e in wiki),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200, help="dev subset (seed 0); 0 = full dev")
    ap.add_argument("--examples", type=int, default=5, help="dev rows to print with what was retrieved")
    args = ap.parse_args()

    rows = load_split("qa", "dev", n=args.n or None)
    scores: dict[str, list[float]] = {}
    for row in rows:
        for source, text in retrieved_texts(row).items():
            scores.setdefault(source, []).append(overlap(text, row["answer"]))
    for source, values in scores.items():
        print(f"{source:28s} mean overlap {sum(values) / len(values):.3f}")

    for row in rows[: args.examples]:
        print(f"\nQ: {row['question']}\nGOLD: {row['answer']}")
        for neighbour in rag_retriever().nearest(row["id"], row["question"], N_EXAMPLES):
            print("  train:", neighbour["answer"][:140])
        print("  wiki: ", [entry["title"] for entry in knowledge_retriever().nearest(row["id"], N_FACTS)])


if __name__ == "__main__":
    main()
