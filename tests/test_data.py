"""mmcqa.common.data: jsonl helpers, load_split, id and media checks."""

import pytest

from mmcqa.common import data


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


@pytest.mark.parametrize(
    ("preds_name", "folder"),
    [
        ("t2_text_dev_en_Qwen3-VL-4B-Instruct_gold_style_v1.jsonl", "t2_text"),
        ("t1_speech_cascade_dev_en_whisperturbo+Qwen3-VL-4B-Instruct_gold_style_v1.jsonl", "t1_speech_cascade"),
        ("t1_speech_e2e_dev_en_Qwen2.5-Omni-3B_official+firstline.jsonl", "t1_speech_e2e"),
    ],
)
def test_result_path_uses_task_folder_and_preds_name(preds_name, folder):
    path = data.result_path(data.PREDS_DIR / preds_name)

    assert path == data.RESULTS_DIR / folder / preds_name.replace(".jsonl", ".json")


def test_result_path_rejects_unknown_task():
    with pytest.raises(ValueError):
        data.result_path("t3_video_dev_en_model_p1.jsonl")


def test_run_meta_written_then_checked_on_resume(tmp_path):
    preds = tmp_path / "t2_text_dev_en_m_p.jsonl"
    settings = {"model_id": "org/m", "dtype": "float16", "load_4bit": False}

    meta = data.save_run_meta(preds, settings)
    assert data.meta_path(preds).name == "t2_text_dev_en_m_p.meta.json"
    assert meta["settings"] == settings and "rows_before_meta" not in meta
    assert data.save_run_meta(preds, settings) == meta  # same settings: resume is fine

    with pytest.raises(ValueError, match="load_4bit"):
        data.save_run_meta(preds, {**settings, "load_4bit": True})


def test_run_meta_marks_rows_from_before(tmp_path):
    meta = data.save_run_meta(tmp_path / "old.jsonl", {"model_id": "org/m"}, n_done=200)

    assert meta["rows_before_meta"] == 200


def test_require_media_raises_on_missing_file(fake_data):
    rows = data.load_split("qa", "dev")
    data.require_media(rows)  # all images exist in the fixture

    rows[0]["image_path"] = str(fake_data / "nope.jpg")
    with pytest.raises(FileNotFoundError, match="1 media files"):
        data.require_media(rows)


def test_index_path_uses_split_and_short_model_name():
    path = data.index_path("dev", "google/siglip2-so400m-patch14-384")

    assert path == data.INDEX_DIR / "dev_siglip2-so400m-patch14-384.npz"
    assert data.WIKI_KB.parent == data.INDEX_DIR
