"""mmcqa.t2_text.lora and adapter paths: label masking and settings. No model, torch or GPU needed."""

from types import SimpleNamespace

import pytest

from mmcqa.common.data import MODELS_DIR, adapter_path
from mmcqa.t2_text.lora import TRAIN_PROMPTS, answer_spans, answer_suffix, limit_image_tokens
from mmcqa.t2_text.prompts import PROMPTS
from mmcqa.t2_text.vlm import chat_messages

PROMPT = "<|im_start|>user\nWhat dish is this?<|im_end|>\n<|im_start|>assistant\n"


def test_answer_suffix_is_the_answer_and_end_of_turn():
    full = PROMPT + "The dish is mansaf.<|im_end|>\n"

    assert answer_suffix(PROMPT, full, "The dish is mansaf.") == "The dish is mansaf.<|im_end|>\n"


def test_answer_suffix_raises_when_the_template_adds_text_before_the_answer():
    full = PROMPT + "<think>\n\n</think>\n\nThe dish is mansaf.<|im_end|>\n"

    with pytest.raises(ValueError, match="before the answer"):
        answer_suffix(PROMPT, full, "The dish is mansaf.")


def test_answer_suffix_raises_when_the_prompt_is_not_a_prefix():
    with pytest.raises(ValueError, match="does not start"):
        answer_suffix(PROMPT, "<|im_start|>system\n" + PROMPT + "A.<|im_end|>\n", "A.")


def test_answer_spans_are_the_last_tokens_of_each_right_padded_row():
    assert answer_spans([10, 7], [3, 2]) == [(7, 10), (5, 7)]


@pytest.mark.parametrize("n_answer", [0, 10])
def test_answer_spans_reject_rows_without_prompt_or_answer(n_answer):
    with pytest.raises(ValueError):
        answer_spans([10], [n_answer])


def test_answer_spans_need_one_count_per_row():
    with pytest.raises(ValueError):
        answer_spans([10, 7], [3])


def test_train_prompts_have_no_train_examples_in_them():
    assert all("{examples}" not in PROMPTS[p] and "{target_words}" not in PROMPTS[p] for p in TRAIN_PROMPTS)


def test_limit_image_tokens_caps_only_the_longest_edge():
    processor = SimpleNamespace(image_processor=SimpleNamespace(size={"shortest_edge": 65536, "longest_edge": 2**24}))

    limit_image_tokens(processor, 512)

    assert processor.image_processor.size == {"shortest_edge": 65536, "longest_edge": 512 * 32 * 32}


def test_chat_messages_add_the_assistant_turn_only_with_an_answer():
    assert [m["role"] for m in chat_messages("img", "q")] == ["user"]
    assert chat_messages("img", "q", "a")[1] == {"role": "assistant", "content": [{"type": "text", "text": "a"}]}


def test_adapter_path_is_under_models():
    assert adapter_path("lora_r16") == MODELS_DIR / "lora_r16"


@pytest.mark.parametrize("name", ["", "lora/x", "lora r16", "lr1e.4"])
def test_adapter_path_rejects_names_that_break_file_names(name):
    with pytest.raises(ValueError):
        adapter_path(name)
