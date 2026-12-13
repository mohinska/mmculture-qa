"""Helpers for training on the model's own answers: rejection sampling (scripts/run_rejection_sampling.py) and GRPO
(scripts/train_grpo.py).

Both methods use train rows that the adapter was NOT trained on (`unseen_rows`): on its own training rows the adapter
has memorised the gold answers, so its samples would say nothing about how it answers new questions.
Pure functions only (no torch), so the tests need no model.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Callable, Sequence

from mmcqa.common.data import check_ids, load_split
from mmcqa.common.metrics import f1_one

N_SEEN = 4000  # train rows of lora_r16_n4000 and lora_rag_r16_n4000: load_split("qa", "train", n=4000, seed=0)


def unseen_rows(n_seen: int = N_SEEN, seed: int = 0) -> list[dict]:
    """Train rows outside the subset that train_lora.py --n <n_seen> --seed <seed> trained on, in file order."""
    rows = load_split("qa", "train")
    if check_ids(rows)["duplicates"]:
        raise ValueError("train ids are not unique: selection by id would mix up rows")
    seen = {r["id"] for r in load_split("qa", "train", n=n_seen, seed=seed)}
    return [r for r in rows if r["id"] not in seen]


def split_val(rows: list[dict], n_val: int, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """(val, pool): n_val random rows to pick the best checkpoint on, and the rest, in a seeded order."""
    shuffled = random.Random(seed).sample(rows, len(rows))
    return shuffled[:n_val], shuffled[n_val:]


def best_samples(
    candidates: dict[str, list[str]],
    gold: dict[str, str],
    threshold: float,
    score: Callable[[str, str], float] = f1_one,
) -> list[dict]:
    """Per id the candidate closest to the gold answer, if its score reaches `threshold`: rows {id, answer, f1}.

    The gold answer only chooses among the model's own answers; it is never the training target itself."""
    missing = [i for i in candidates if i not in gold]
    if missing:
        raise ValueError(f"{len(missing)} candidate ids have no gold answer, e.g. {missing[:3]}")
    selected = []
    for row_id, texts in candidates.items():
        scored = {text: score(text, gold[row_id]) for text in dict.fromkeys(texts)}  # equal answers are scored once
        best = max(scored, key=scored.get)
        if scored[best] >= threshold:
            selected.append({"id": row_id, "answer": best, "f1": scored[best]})
    return selected


def replace_answers(rows: list[dict], targets: list[dict]) -> list[dict]:
    """The rows whose id is in `targets`, with their answer replaced by the target's (train_lora.py --targets)."""
    answer_of = {t["id"]: t["answer"] for t in targets}
    if len(answer_of) != len(targets):
        raise ValueError("targets: an id occurs twice")
    unknown = answer_of.keys() - {r["id"] for r in rows}
    if unknown:
        raise ValueError(f"{len(unknown)} target ids are not in the rows, e.g. {sorted(unknown)[:3]}")
    return [{**r, "answer": answer_of[r["id"]]} for r in rows if r["id"] in answer_of]


def group_advantages(rewards: Sequence[float], std_floor: float = 0.02) -> list[float]:
    """(reward - group mean) / max(group std, std_floor): above-average answers push up, below-average push down.

    The floor keeps a group whose answers are nearly equal (BERTScore spread of a few thousandths) from being blown
    up into a full-size update by the division; a group of identical rewards gets all zeros."""
    mean = statistics.fmean(rewards)
    scale = max(statistics.pstdev(rewards), std_floor)
    return [(r - mean) / scale for r in rewards]


def completion_ids(generated: list[list[int]], eos_ids: set[int]) -> list[list[int]]:
    """Each generated token list cut after its first end-of-turn token (kept: it is part of the answer)."""
    cut = []
    for tokens in generated:
        end = next((i + 1 for i, token in enumerate(tokens) if token in eos_ids), len(tokens))
        cut.append(tokens[:end])
    return cut
