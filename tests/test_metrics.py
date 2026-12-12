"""mmcqa.common.metrics: WER with Whisper text normalization (no torch needed)."""

import pytest

from mmcqa.common.metrics import f1_one, wer, wer_one


def test_f1_one_empty_answer_is_zero_without_loading_the_scorer():
    assert f1_one("", "a gold answer") == 0.0
    assert f1_one("   ", "a gold answer") == 0.0


def test_wer_ignores_case_and_punctuation():
    assert wer_one("what is THIS dish?", "What is this dish") == 0.0


def test_wer_one_counts_a_lost_name():
    assert wer_one("what is the dish", "what is the kushari dish") == pytest.approx(1 / 5)


def test_wer_one_empty_reference():
    assert wer_one("", "") == 0.0
    assert wer_one("extra words", "") == 1.0


def test_corpus_wer_skips_empty_references():
    assert wer(["hello world", "anything"], ["hello world", ""]) == 0.0


def test_corpus_wer_length_mismatch():
    with pytest.raises(ValueError):
        wer(["a"], ["a", "b"])
