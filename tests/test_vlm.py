"""mmcqa.t2_text.vlm: which processor an adapter folder gets (no torch, no model)."""

import json

from mmcqa.t2_text import vlm
from mmcqa.t2_text.lora import MAX_IMAGE_TOKENS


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
