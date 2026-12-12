"""mmcqa.t2_text: prompts and run settings. No model is loaded."""

import argparse
from types import SimpleNamespace

import numpy as np
import pytest

from mmcqa.t2_text import fewshot, knowledge, prompts, rag
from mmcqa.t2_text.prompts import PROMPTS, build_prompt, uses_knowledge, uses_retrieval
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


# ---------------------------------------------------------------- retrieval by image (rag.py)

RAG_TRAIN = [
    {"id": "mansaf", "question": "What dish is shown?", "answer": "The dish is mansaf, from Jordan."},
    {"id": "mosque", "question": "What dish is shown?", "answer": "The building is the Blue Mosque."},
    {"id": "mosque", "question": "Which mosque is this?", "answer": "The mosque is the Blue Mosque in Istanbul."},
]
# 2-d unit vectors: the query photo "dev_dish" looks like the mansaf photo, "dev_mosque" like the mosque photo
VECTORS = {
    "mansaf": np.array([1.0, 0.0]),
    "mosque": np.array([0.0, 1.0]),
    "dev_dish": np.array([0.96, 0.28]),
    "dev_mosque": np.array([0.0, 1.0]),
}


@pytest.fixture
def fake_rag(monkeypatch):
    retriever = rag.RagRetriever(RAG_TRAIN, VECTORS)
    monkeypatch.setattr(rag, "rag_retriever", lambda: retriever)
    return retriever


def test_rag_ranks_by_image_before_question(fake_rag):
    # same question text as two train rows: the image decides
    assert fake_rag.nearest("dev_dish", "What dish is shown?", k=1) == [RAG_TRAIN[0]]
    assert fake_rag.nearest("dev_mosque", "What dish is shown?", k=1) == [RAG_TRAIN[1]]


def test_rag_never_returns_rows_of_the_same_image(fake_rag):
    # a train row as the query (LoRA training): its own answer and the other question on its image are left out
    assert fake_rag.nearest("mosque", "Which mosque is this?", k=3)[0] == RAG_TRAIN[0]
    assert np.isinf(fake_rag.scores("mosque", "Which mosque is this?")[1:]).all()


def test_rag_needs_an_embedding_for_the_query(fake_rag):
    with pytest.raises(KeyError, match="build_image_index"):
        fake_rag.nearest("unknown", "What dish is shown?", k=1)


def test_rag_index_round_trip(tmp_path):
    path = tmp_path / "index" / "dev_model.npz"
    rag.save_index(path, ["a", "b"], np.eye(2, dtype=np.float16))

    vectors = rag.load_index(path)

    assert list(vectors) == ["a", "b"] and vectors["b"].tolist() == [0.0, 1.0]
    with pytest.raises(ValueError, match="unique id"):
        rag.save_index(path, ["a", "a"], np.eye(2))


@pytest.mark.parametrize("prompt_id", ["rag_v1", "rag_length_v1"])
def test_rag_prompts_show_the_image_neighbours(fake_rag, fake_train, prompt_id):
    prompt = build_prompt("What dish is shown?", prompt_id, image_id="dev_dish")

    assert "mansaf" in prompt and "{" not in prompt
    assert uses_retrieval(prompt_id) and not uses_retrieval("fewshot_v1")
    with pytest.raises(ValueError, match="image_id"):
        build_prompt("What dish is shown?", prompt_id)


# ---------------------------------------------------------------- Wikipedia background (knowledge.py)


def test_candidate_names_drop_sentence_starters_and_keep_particles():
    answers = [
        "The Dome of the Rock in Jerusalem is an Islamic shrine.",
        "This is the Dome of the Rock, shown in Arabic and English.",
    ]

    assert knowledge.candidate_names(answers, min_count=2) == ["Dome of the Rock"]
    assert "Jerusalem" in knowledge.candidate_names(answers) and "and English" not in knowledge.candidate_names(answers)


def test_short_summary_ends_at_a_sentence():
    text = "Mansaf is a dish. " + " ".join(["word"] * 80)

    assert knowledge.short_summary(text, max_words=10) == "Mansaf is a dish."
    assert knowledge.short_summary("Short.", max_words=10) == "Short."


KB = [
    {"title": "Mansaf", "summary": "Mansaf is the national dish of Jordan."},
    {"title": "Blue Mosque", "summary": "A mosque."},
]


@pytest.fixture
def fake_kb(monkeypatch):
    entry_vectors = {"Mansaf": np.array([1.0, 0.0]), "Blue Mosque": np.array([0.0, 1.0])}
    retriever = knowledge.KnowledgeRetriever(KB, entry_vectors, VECTORS)
    monkeypatch.setattr(knowledge, "knowledge_retriever", lambda: retriever)
    return retriever


def test_knowledge_ranks_entries_by_image(fake_kb):
    assert fake_kb.nearest("dev_dish", k=1) == [KB[0]]
    assert fake_kb.nearest("dev_mosque", k=2) == [KB[1], KB[0]]


def test_rag_wiki_prompt_has_examples_and_background(fake_rag, fake_kb):
    prompt = build_prompt("What dish is shown?", "rag_wiki_v1", image_id="dev_dish")

    assert "national dish of Jordan" in prompt and "from Jordan" in prompt and "{" not in prompt
    assert uses_knowledge("rag_wiki_v1") and not uses_knowledge("rag_v1")


class FakeSession:
    """requests.Session stand-in: one canned JSON page per call."""

    def __init__(self, status, page):
        self.status, self.page, self.urls = status, page, []

    def get(self, url, timeout):
        self.urls.append(url)
        return SimpleNamespace(status_code=self.status, json=lambda: self.page)


def test_fetch_summary_keeps_standard_pages_only():
    page = {"type": "standard", "title": "Dome of the Rock", "extract": "The Dome of the Rock is a shrine."}
    session = FakeSession(200, page)

    assert knowledge.fetch_summary(session, "Dome of the Rock") == {
        "title": "Dome of the Rock",
        "summary": "The Dome of the Rock is a shrine.",
    }
    assert session.urls[0].endswith("/Dome_of_the_Rock")
    assert knowledge.fetch_summary(FakeSession(200, page | {"type": "disambiguation"}), "Dome") is None
    assert knowledge.fetch_summary(FakeSession(404, {}), "Nowhere") is None
