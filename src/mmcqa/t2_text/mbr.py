"""Minimum Bayes risk (MBR) choice among sampled answers: the answer most similar to all the others.

The leaderboard metric is a similarity (BERTScore F1), so the answer closest to the rest of the samples is the one
with the best expected score; a single greedy or sampled answer is only one draw. Same idea as the majority vote
(self-consistency) for numeric answers, with similarity instead of equality.
"""

from collections import Counter
from collections.abc import Callable

from mmcqa.common.metrics import f1_one


def pick_mbr(candidates: list[str], similarity: Callable[[str, str], float] = f1_one) -> str:
    """The candidate with the highest summed similarity to the other candidates (the first one on a tie).

    Equal candidates count as many times as they occur and are never compared with the scorer (similarity 1), so a
    repeated answer wins over a rare one. `similarity` must be symmetric (BERTScore F1 is)."""
    if not candidates:
        raise ValueError("pick_mbr: no candidates")
    counts = Counter(candidates)
    texts = list(counts)
    sim = [[1.0] * len(texts) for _ in texts]
    for i, a in enumerate(texts):
        for j in range(i + 1, len(texts)):
            sim[i][j] = sim[j][i] = similarity(a, texts[j])
    totals = [sum((counts[b] - (i == j)) * sim[i][j] for j, b in enumerate(texts)) for i in range(len(texts))]
    return texts[totals.index(max(totals))]
