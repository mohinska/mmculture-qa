"""mmcqa.t2_text: prompts and run settings. No model is loaded."""

import argparse

import pytest

from mmcqa.t2_text.prompts import PROMPTS, build_prompt
from mmcqa.t2_text.vlm import MAX_NEW_TOKENS, add_model_args, quant_config, run_settings


@pytest.mark.parametrize("prompt_id", ["plain", "gold_style_v1"])
def test_build_prompt_puts_the_stripped_question_in(prompt_id):
    prompt = build_prompt("  What dish is this? ", prompt_id)

    assert "What dish is this?" in prompt and "{question}" not in prompt


def test_official_prompt_has_no_question_slot():
    assert "{question}" not in PROMPTS["official"]  # run_vlm.py sends the question as a separate item


def test_run_settings_records_what_changes_the_answers():
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument("--prompt-id", default="gold_style_v1")
    args = ap.parse_args(["--model", "Qwen/Qwen3-VL-4B-Instruct", "--load-4bit"])

    settings = run_settings(args, "t1_speech_cascade", MAX_NEW_TOKENS, asr="whisper-large-v3-turbo")

    assert settings["model_id"] == "Qwen/Qwen3-VL-4B-Instruct" and settings["load_4bit"] is True
    assert settings["asr"] == "whisper-large-v3-turbo" and settings["max_new_tokens"] == MAX_NEW_TOKENS
    assert args.n == 200  # fast dev default


def test_no_quantization_without_4bit():
    assert quant_config("float16", load_4bit=False) is None
