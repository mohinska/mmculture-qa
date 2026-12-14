"""mmcqa.t2_text.vlm: which processor an adapter folder gets, Qwen2.5-Omni messages (no torch, no model)."""

import json

import pytest

from mmcqa.t2_text import vlm
from mmcqa.t2_text.lora import MAX_IMAGE_TOKENS
from mmcqa.t2_text.prompts import OFFICIAL


def test_has_processor_only_with_an_image_processor_config(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")  # a trainer checkpoint has this
    assert not vlm.has_processor(tmp_path)

    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert vlm.has_processor(tmp_path)


def test_has_processor_accepts_the_newer_file_name(tmp_path):
    (tmp_path / "processor_config.json").write_text("{}", encoding="utf-8")

    assert vlm.has_processor(tmp_path)


def test_adapter_image_cap_from_train_meta(tmp_path):
    meta = {"settings": {"max_image_tokens": 256}}
    (tmp_path / "train_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    assert vlm.adapter_image_cap(tmp_path) == 256


def test_adapter_image_cap_defaults_to_the_training_default(tmp_path):
    assert vlm.adapter_image_cap(tmp_path) == MAX_IMAGE_TOKENS


def test_omni_messages_with_a_text_question_keep_the_official_baseline_layout():
    messages = vlm.omni_messages("img.jpg", OFFICIAL, question="What is this?")

    assert messages[0] == {"role": "system", "content": [{"type": "text", "text": vlm.OMNI_SYSTEM}]}
    assert messages[1]["content"] == [
        {"type": "image", "image": "img.jpg"},
        {"type": "text", "text": "What is this?"},
        {"type": "text", "text": OFFICIAL},
    ]


def test_omni_messages_with_audio_put_the_clip_where_the_question_was():
    content = vlm.omni_messages("img.jpg", "Answer.", audio_path="q.wav")[1]["content"]

    assert content == [
        {"type": "image", "image": "img.jpg"},
        {"type": "audio", "audio": "q.wav"},
        {"type": "text", "text": "Answer."},
    ]


@pytest.mark.parametrize("asked", [{}, {"question": "q", "audio_path": "q.wav"}])
def test_omni_messages_need_exactly_one_question(asked):
    with pytest.raises(ValueError, match="exactly one"):
        vlm.omni_messages("img.jpg", "Answer.", **asked)
