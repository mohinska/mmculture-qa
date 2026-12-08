"""mmcqa.t2_text.viewer: preds files joined with gold and per-example scores (no torch, no scoring)."""

import json

import pytest

from mmcqa.common import data
from mmcqa.t2_text import viewer


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _write_run(name, answers, f1s):
    preds_file = data.PREDS_DIR / f"t2_text_dev_en_{name}.jsonl"
    _write_jsonl(preds_file, [{"id": i, "answer": a, "lang": "en"} for i, a in answers.items()])
    _write_jsonl(data.scores_path(preds_file), [{"id": i, "p": f, "r": f, "f1": f} for i, f in f1s.items()])
    return preds_file


@pytest.fixture
def fake_runs(fake_data, tmp_path, monkeypatch):
    """Gold dev split with unique ids img0-img2; run m_a answers all three, run m_b only img0 and img1."""
    gold = [{"id": f"img{k}", "image": f"images/img{k}.jpg", "question": f"q{k}", "answer": f"a{k}"} for k in range(3)]
    _write_jsonl(fake_data / "qa" / "mena" / "dev_en.jsonl", gold)
    monkeypatch.setattr(data, "PREDS_DIR", tmp_path / "preds")
    _write_run("m_a", {"img0": "x", "img1": "y", "img2": "z"}, {"img0": 0.9, "img1": 0.8, "img2": 0.7})
    _write_run("m_b", {"img1": "", "img0": "w"}, {"img1": 0.0, "img0": 0.5})


def test_list_runs_skips_scores_files(fake_runs):
    assert list(viewer.list_runs("dev")) == ["m_a", "m_b"]


def test_build_table_joins_by_id_on_common_ids(fake_runs):
    table = viewer.build_table("dev", viewer.list_runs("dev")).set_index("id")

    assert sorted(table.index) == ["img0", "img1"]
    assert table.loc["img0", "gold"] == "a0"
    assert table.loc["img0", viewer.answer_col("m_b")] == "w"
    assert table.loc["img1", viewer.f1_col("m_a")] == 0.8
    assert table.loc["img1", viewer.answer_col("m_b")] == ""


def test_load_run_needs_scores(fake_runs):
    preds_file = viewer.list_runs("dev")["m_a"]
    data.scores_path(preds_file).unlink()
    with pytest.raises(FileNotFoundError, match="make reproduce"):
        viewer.load_run(preds_file)


def test_load_run_rejects_scores_of_other_ids(fake_runs):
    preds_file = _write_run("m_c", {"img0": "x", "img1": "y"}, {"img0": 0.9})
    with pytest.raises(ValueError, match="other ids"):
        viewer.load_run(preds_file)


def test_build_table_rejects_duplicate_gold_ids(fake_data, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "PREDS_DIR", tmp_path / "preds")
    with pytest.raises(ValueError, match="not unique"):
        viewer.build_table("dev", {})
