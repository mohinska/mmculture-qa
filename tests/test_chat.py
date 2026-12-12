"""mmcqa.t2_text.chat: adapters in models/, prompt choice of the viewer chat (no torch, no model)."""

import json

import pytest

from mmcqa.common import data
from mmcqa.t2_text import chat
from mmcqa.t2_text.prompts import uses_retrieval


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    """models/ with adapter a_rag (trained with rag_v1), adapter b_plain (no train_meta.json) and a non-adapter."""
    models = tmp_path / "models"
    for name in ("a_rag", "b_plain"):
        (models / name).mkdir(parents=True)
        (models / name / "adapter_config.json").write_text("{}", encoding="utf-8")
    meta = {"settings": {"model": "org/base", "prompt_id": "rag_v1"}}
    (models / "a_rag" / "train_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (models / "checkpoints_only").mkdir()
    (models / "a_rag.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(data, "MODELS_DIR", models)
    monkeypatch.setattr(chat, "MODELS_DIR", models)
    return models


def test_local_adapters_lists_folders_with_adapter_config(models_dir):
    assert chat.local_adapters() == ["a_rag", "b_plain"]


def test_local_adapters_without_models_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "MODELS_DIR", tmp_path / "missing")

    assert chat.local_adapters() == []


def test_chat_prompts_drop_retrieval_for_uploads_and_official():
    with_ids = chat.chat_prompts(with_retrieval=True)
    uploads = chat.chat_prompts(with_retrieval=False)

    assert "official" not in with_ids
    assert "rag_v1" in with_ids
    assert not any(uses_retrieval(p) for p in uploads)
    assert "gold_style_v1" in uploads


def test_default_prompt_is_the_training_prompt_when_offered(models_dir):
    assert chat.default_prompt("a_rag", chat.chat_prompts(with_retrieval=True)) == "rag_v1"
    assert chat.default_prompt("a_rag", chat.chat_prompts(with_retrieval=False)) == chat.DEFAULT_PROMPT
    assert chat.default_prompt("b_plain", chat.chat_prompts(with_retrieval=True)) == chat.DEFAULT_PROMPT
    assert chat.default_prompt(None, chat.chat_prompts(with_retrieval=True)) == chat.DEFAULT_PROMPT


def test_every_device_has_a_dtype():
    assert set(chat.DEVICE_DTYPES) == {"cuda", "mps", "cpu"}
