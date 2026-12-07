"""mmcqa.t2_text: prompts and run settings. No model is loaded."""

import argparse

import pytest

from mmcqa.t2_text import fewshot, prompts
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


TRAIN = [
    {"question": "What dish is served in the image?", "answer": "The dish is mansaf, the national dish of Jordan."},
    {"question": "Which mosque is shown, and why is it significant?", "answer": " ".join(["word"] * 30)},
    {"question": "What airline is featured in the image?", "answer": "The airline is Kuwait Airways."},
]


@pytest.fixture
def fake_train(monkeypatch):
    retriever = fewshot.Retriever(TRAIN)
    monkeypatch.setattr(prompts, "train_retriever", lambda: retriever)
    monkeypatch.setattr(fewshot, "train_retriever", lambda: retriever)
    return retriever


def test_retriever_puts_the_closest_train_question_first(fake_train):
    assert fake_train.nearest("Which dish is this?", k=1) == [TRAIN[0]]
    assert fake_train.nearest("zzz", k=3) == []  # no shared word, no example


def test_target_words_is_the_median_length_of_the_neighbours(fake_train):
    assert fewshot.target_words("What is the significance of the mosque?", k=1) == 30


@pytest.mark.parametrize("prompt_id", ["length_v1", "fewshot_v1", "fewshot_length_v1"])
def test_new_prompts_fill_every_slot(fake_train, prompt_id):
    prompt = build_prompt("What dish is this?", prompt_id)

    assert "What dish is this?" in prompt and "{" not in prompt
    assert ("mansaf" in prompt) == prompt_id.startswith("fewshot")
