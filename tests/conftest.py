"""Fake MMCultureQA layout in a temp folder, so tests need no download and no HF token."""

import json

import pytest

from mmcqa.common import data


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    """data/qa and data/sqa dev splits with 5 images; image "img2" has two questions."""
    root = tmp_path / "data"
    ids = ["img0", "img1", "img2", "img2", "img3", "img4"]
    qa = [{"id": i, "image": f"images/{i}.jpg", "question": f"q{k}", "answer": f"a{k}"} for k, i in enumerate(ids)]
    sqa = [{"id": i, "image": f"images/{i}.jpg", "audio": f"audio/{i}_{k}.wav"} for k, i in enumerate(ids)]
    _write_jsonl(root / "qa" / "mena" / "dev_en.jsonl", qa)
    _write_jsonl(root / "sqa" / "mena" / "dev_en.jsonl", sqa)
    images = root / "archives" / "images"
    images.mkdir(parents=True)
    for i in set(ids):
        (images / f"{i}.jpg").write_bytes(b"jpg")
    monkeypatch.setattr(data, "DATA", root)
    return root
