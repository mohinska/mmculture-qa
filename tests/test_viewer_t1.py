"""mmcqa.t1_speech.viewer: Task 1 runs with their transcripts (no torch, no scoring)."""

import json

import pytest

from mmcqa.common import data
from mmcqa.t1_speech import viewer


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _write_run(kind, name, ids, asr=None):
    preds_file = data.PREDS_DIR / f"t1_speech_{kind}_dev_en_{name}.jsonl"
    _write_jsonl(preds_file, [{"id": i, "answer": f"ans {i}", "lang": "en"} for i in ids])
    _write_jsonl(data.scores_path(preds_file), [{"id": i, "p": 0.5, "r": 0.5, "f1": 0.5} for i in ids])
    if asr:
        data.meta_path(preds_file).write_text(json.dumps({"settings": {"asr": asr}}), encoding="utf-8")
    return preds_file


@pytest.fixture
def fake_t1(fake_data, tmp_path, monkeypatch):
    """Unique-id gold split img0-img1, a cascade run with an ASR file and an end-to-end run without one."""
    gold = [{"id": f"img{k}", "image": f"images/img{k}.jpg", "question": f"q{k}", "answer": f"a{k}"} for k in range(2)]
    _write_jsonl(fake_data / "qa" / "mena" / "dev_en.jsonl", gold)
    monkeypatch.setattr(data, "PREDS_DIR", tmp_path / "preds")
    monkeypatch.setattr(data, "ASR_DIR", tmp_path / "asr")
    _write_run("cascade", "whisper+vlm_p", ["img0", "img1"], asr="whisper")
    _write_run("e2e", "omni_p", ["img0", "img1"])
    _write_jsonl(
        data.asr_path("dev", "whisper"),
        [{"id": "img0", "transcript": "heard 0", "wer": 0.0}, {"id": "img1", "transcript": "heard 1", "wer": 0.5}],
    )


def test_list_runs_names_the_kind(fake_t1):
    assert list(viewer.list_runs("dev")) == ["cascade_whisper+vlm_p", "e2e_omni_p"]


def test_build_table_adds_transcripts_to_cascade_runs_only(fake_t1):
    table = viewer.build_table("dev", viewer.list_runs("dev")).set_index("id")

    assert table.loc["img1", viewer.transcript_col("cascade_whisper+vlm_p")] == "heard 1"
    assert table.loc["img1", viewer.wer_col("cascade_whisper+vlm_p")] == 0.5
    assert viewer.transcript_col("e2e_omni_p") not in table


def test_audio_paths_are_empty_without_the_sqa_split(fake_t1, tmp_path, monkeypatch):
    assert set(viewer.audio_paths("dev")) >= {"img0", "img1"}
    monkeypatch.setattr(data, "DATA", tmp_path / "nowhere")
    assert viewer.audio_paths("dev") == {}
