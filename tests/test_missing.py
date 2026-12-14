"""mmcqa.t2_text.missing: what the viewer lacks on this machine, and the one download of all of it (no network)."""

import pytest

from mmcqa.common import data, hub
from mmcqa.t2_text import chat, missing

RUN = "preds/t2_text_dev_en_model_prompt.jsonl"


@pytest.fixture
def complete(fake_data, tmp_path, monkeypatch):
    """Tokens (both runs repos), dev data, one scored run, the Chat adapters and the base model are all here."""
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setenv(hub.task_env(1), "me/mmcqa-runs-task1")
    monkeypatch.setenv(hub.task_env(2), "me/mmcqa-runs")
    monkeypatch.setattr(data, "OUT", tmp_path)
    (tmp_path / "preds").mkdir()
    (tmp_path / RUN).write_text("{}\n", encoding="utf-8")
    data.scores_path(tmp_path / RUN).write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(chat, "local_adapters", lambda: ["lora_a", "lora_b"])
    monkeypatch.setattr(missing, "try_to_load_from_cache", lambda *args: "/cache/config.json")
    return tmp_path


def test_nothing_missing_gives_no_categories(complete):
    assert missing.find(2, [RUN]) == {}


def test_each_category_names_what_is_missing(complete, monkeypatch):
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setattr(data, "DATA", complete / "no_data")
    monkeypatch.setattr(chat, "local_adapters", lambda: [])
    monkeypatch.setattr(missing, "try_to_load_from_cache", lambda *args: None)
    data.scores_path(complete / RUN).unlink()

    on_hub = [
        "preds/t2_text_dev_en_other_prompt.jsonl",  # on the Hub without scores
        "preds/t2_text_dev_en_good_prompt.jsonl",  # on the Hub with them: the download brings both
        "preds/t2_text_dev_en_good_prompt.scores.jsonl",
        "preds/t1_speech_x_dev_en_y.jsonl",  # Task 1: not asked for
        "preds/t2_text_dev_en_other_prompt.candidates.jsonl",  # MBR candidates: not a run
    ]
    found = missing.find(2, on_hub, adapters_on_hub=["lora_a", "lora_b", "lora_c"])

    assert list(found) == ["Settings", "Data", "Runs", "Scores", "Models"]
    assert found["Runs"] == ["t2_text_dev_en_good_prompt", "t2_text_dev_en_other_prompt"]
    assert found["Scores"] == ["t2_text_dev_en_model_prompt", "t2_text_dev_en_other_prompt"]
    assert len(found["Models"]) == 4  # the three Hub adapters (none is local here) and the base model


def test_task_1_wants_the_audio_too(complete):
    assert missing.find(2, [RUN]) == {}
    assert missing.find(1, []) == {"Data": ["6 of 6 dev audio files"]}


def test_fetch_downloads_every_step_and_reports_the_failed_ones(complete, monkeypatch):
    calls = []
    monkeypatch.setattr(missing, "download_data", lambda task: calls.append(("data", task)))
    monkeypatch.setattr(hub, "pull", lambda patterns, tasks: calls.append(("pull", patterns, tasks)))
    monkeypatch.setattr(hub, "pull_adapter", lambda name: calls.append(("adapter", name)))
    monkeypatch.setattr(chat, "local_adapters", lambda: [])
    monkeypatch.setattr(missing, "try_to_load_from_cache", lambda *args: None)

    def no_access(repo, token):
        raise OSError("gated")

    monkeypatch.setattr(missing, "snapshot_download", no_access)

    errors = missing.fetch(
        2, {"Data": ["x"], "Runs": ["r"], "Scores": ["r"], "Models": ["m"]}, adapters_on_hub=["lora_a", "lora_b"]
    )

    assert calls == [
        ("data", 2),
        ("pull", ["preds/t2_text_dev_*"], (2,)),  # Runs and Scores share one pull
        ("adapter", "lora_a"),
        ("adapter", "lora_b"),
    ]
    assert errors == ["Base model: gated"]


def test_only_adapters_of_the_hub_that_are_not_local_are_missing(complete):
    assert missing.adapters_missing(["lora_a", "lora_new"]) == ["lora_new"]
    assert missing.adapters_missing(None) == []  # the Hub was not reachable: nothing is claimed missing
