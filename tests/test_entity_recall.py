"""mmcqa.t2_text.entity_recall: matching and scoring without spaCy (a doc is a list of entities)."""

from types import SimpleNamespace

import pytest

from mmcqa.t2_text import entity_recall as er


def _doc(*ents):
    return SimpleNamespace(ents=[SimpleNamespace(text=text, label_=label) for text, label in ents])


def test_entities_of_keeps_cultural_labels_and_drops_numbers_and_the_question_words():
    doc = _doc(("The Burj Khalifa", "WORK_OF_ART"), ("2010", "DATE"), ("two", "CARDINAL"), ("Dubai", "GPE"))

    assert er.entities_of(doc, "What is in Dubai?") == ["burj khalifa"]


def test_entities_of_has_each_entity_once():
    doc = _doc(("Arabic", "LANGUAGE"), ("the Arabic", "LANGUAGE"))

    assert er.entities_of(doc, "q") == ["arabic"]


def test_mentions_strict_needs_the_whole_entity_as_words():
    assert er.mentions("It is the Burj Khalifa, in Dubai.", "burj khalifa", lenient=False)
    assert not er.mentions("It is the Khalifa Tower.", "burj khalifa", lenient=False)
    assert not er.mentions("The Moroccan one.", "morocco", lenient=False)


def test_mentions_lenient_needs_half_of_the_words():
    assert er.mentions("It is the Khalifa Tower.", "burj khalifa", lenient=True)
    assert not er.mentions("It is a tower.", "burj khalifa", lenient=True)


def test_score_run_averages_over_examples_with_entities():
    entities = {"a": ["burj khalifa", "dubai"], "b": [], "c": ["petra"]}
    preds = [
        {"id": "a", "answer": "The Burj Khalifa in Cairo."},
        {"id": "b", "answer": "anything"},
        {"id": "c", "answer": None},
    ]

    result = er.score_run(entities, preds)

    assert result["n_with_entities"] == 2
    assert result["n_without_entities"] == 1
    assert result["entity_recall_strict"] == pytest.approx((0.5 + 0.0) / 2)


def test_score_run_rejects_ids_that_are_not_in_the_gold():
    with pytest.raises(ValueError, match="not in the gold"):
        er.score_run({"a": ["x"]}, [{"id": "z", "answer": "x"}])


def test_worst_examples_lists_the_most_missed_first():
    entities = {"a": ["x", "y"], "b": ["z"]}
    preds = [{"id": "a", "answer": "nothing"}, {"id": "b", "answer": "z"}]

    rows = er.worst_examples(entities, preds, k=5)

    assert [r["id"] for r in rows] == ["a"]
    assert rows[0]["missed"] == ["x", "y"]
