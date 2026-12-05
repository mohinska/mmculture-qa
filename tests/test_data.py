"""shared/data.py: jsonl helpers, load_split, id and media checks."""

import pytest

import data


def test_jsonl_roundtrip_and_append(tmp_path):
    path = tmp_path / "out" / "rows.jsonl"
    data.save_jsonl([{"id": "a", "answer": "Kunafa"}], path)
    data.save_jsonl([{"id": "b", "answer": "ʿūd"}], path, append=True)

    assert data.load_jsonl(path) == [{"id": "a", "answer": "Kunafa"}, {"id": "b", "answer": "ʿūd"}]


def test_load_split_adds_paths_and_row_idx(fake_data):
    rows = data.load_split("qa", "dev")

    assert len(rows) == 6
    assert [r["row_idx"] for r in rows] == list(range(6))
    assert rows[0]["image_path"] == str(fake_data / "archives" / "images" / "img0.jpg")
    assert all(r["lang"] == "en" and r["split"] == "dev" for r in rows)


def test_load_split_subset_is_the_same_for_qa_and_sqa(fake_data):
    qa = data.load_split("qa", "dev", n=3, seed=0)
    sqa = data.load_split("sqa", "dev", n=3, seed=0)

    assert {r["id"] for r in qa} == {r["id"] for r in sqa}
    assert len({r["id"] for r in qa}) == 3


def test_load_split_rejects_unknown_task():
    with pytest.raises(ValueError):
        data.load_split("vqa", "dev")


def test_check_ids_counts_duplicates(fake_data):
    report = data.check_ids(data.load_split("qa", "dev"))

    assert report == {"rows": 6, "unique_ids": 5, "duplicates": 1}


def test_check_media_finds_missing_audio(fake_data):
    report = data.check_media(data.load_split("sqa", "dev"))

    assert report["image_path"]["missing"] == 0
    assert report["audio_path"]["missing"] == 6


def test_require_answers_rejects_old_pred_format(tmp_path):
    with pytest.raises(ValueError):
        data.require_answers([{"id": "a", "pred": "x"}], tmp_path / "old.jsonl")
