"""shared/format_checker: the leaderboard's own submission parser accepts our preds format."""

import pytest

from submission_io import parse_predictions

GOLD = {"id1", "id2"}


def test_our_preds_rows_are_valid():
    rows = [{"id": "id1", "answer": " Mansaf ", "lang": "en"}, {"id": "id2", "answer": None, "lang": "en"}]

    lang, preds = parse_predictions(rows, GOLD, form_lang="en", fname="prediction.jsonl")

    assert lang == "en"
    assert preds == {"id1": "Mansaf", "id2": ""}


def test_missing_id_is_rejected():
    with pytest.raises(ValueError, match="id mismatch"):
        parse_predictions([{"id": "id1", "answer": "x", "lang": "en"}], GOLD, "en", "prediction.jsonl")


def test_duplicate_id_is_rejected():
    rows = [{"id": "id1", "answer": "x"}, {"id": "id1", "answer": "y"}, {"id": "id2", "answer": "z"}]
    with pytest.raises(ValueError, match="duplicate"):
        parse_predictions(rows, GOLD, "en", "prediction.jsonl")
