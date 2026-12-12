"""Train examples for T2_Text prompts: the train questions closest to the asked one (TF-IDF cosine over words).

Text only: the examples show the answer style and length, their images are not shown to the model.
Needs data/qa/mena/train_en.jsonl (`python scripts/download_data.py train --task qa --no-media`).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from functools import cache

from mmcqa.common.data import load_split

WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the and or of in on at to for from with by is are was were be this that these those it its "
    "what which who whom how why where when does do did can could shown seen image picture photo photograph "
    "depicted featured visible displayed".split()
)


def words(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOPWORDS]


def n_words(text: str) -> int:
    return len(text.split())


class Retriever:
    """Nearest train questions by TF-IDF cosine. Ties go to the earlier train row, so runs are deterministic."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        doc_freq = Counter(w for row in rows for w in set(words(row["question"])))
        self.idf = {w: math.log((1 + len(rows)) / (1 + df)) + 1 for w, df in doc_freq.items()}
        self.postings = defaultdict(list)  # word -> [(row index, weight)]
        for i, row in enumerate(rows):
            for w, weight in self.vector(row["question"]).items():
                self.postings[w].append((i, weight))

    def vector(self, text: str) -> dict[str, float]:
        tf = Counter(w for w in words(text) if w in self.idf)  # unseen words cannot match anything
        vec = {w: count * self.idf[w] for w, count in tf.items()}
        norm = math.sqrt(sum(x * x for x in vec.values())) or 1.0
        return {w: x / norm for w, x in vec.items()}

    def scores(self, question: str) -> dict[int, float]:
        """Cosine similarity to the question for every train row index that shares a word with it."""
        scores = defaultdict(float)
        for w, weight in self.vector(question).items():
            for i, row_weight in self.postings[w]:
                scores[i] += weight * row_weight
        return scores

    def nearest(self, question: str, k: int) -> list[dict]:
        best = sorted(self.scores(question).items(), key=lambda item: (-item[1], item[0]))[:k]
        return [self.rows[i] for i, _ in best]


@cache
def train_retriever() -> Retriever:
    return Retriever(load_split("qa", "train"))


def target_words(question: str, k: int = 10) -> int:
    """Expected answer length in words: the median gold length of the k nearest train questions."""
    lengths = sorted(n_words(row["answer"]) for row in train_retriever().nearest(question, k))
    return lengths[len(lengths) // 2] if lengths else 25  # 25 = about the train median
