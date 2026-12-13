"""pick_mbr: the answer closest to the others wins (a word-overlap similarity stands in for BERTScore)."""

import pytest

from mmcqa.t2_text.mbr import pick_mbr


def overlap(a: str, b: str) -> float:
    """Jaccard similarity of the word sets, symmetric like BERTScore F1."""
    x, y = set(a.split()), set(b.split())
    return len(x & y) / len(x | y)


def test_the_answer_closest_to_the_others_wins_over_an_outlier():
    candidates = ["a red lantern festival", "a red lantern festival in spring", "a tax law", "the red lantern festival"]
    assert pick_mbr(candidates, overlap) == "a red lantern festival"


def test_a_repeated_answer_wins_without_calling_the_scorer_on_equal_texts():
    calls = []

    def counting(a: str, b: str) -> float:
        calls.append((a, b))
        return overlap(a, b)

    assert pick_mbr(["x y", "x y", "x y", "z w"], counting) == "x y"
    assert all(a != b for a, b in calls)


def test_one_candidate_is_returned_as_is():
    assert pick_mbr(["only"], overlap) == "only"


def test_no_candidates_is_an_error():
    with pytest.raises(ValueError):
        pick_mbr([], overlap)
