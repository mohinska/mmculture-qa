"""mmcqa.common.hub: which files go to the runs repo and when a push stops (no network: the Hub calls are faked)."""

import json

import pytest

from mmcqa.common import data, hub


def _write_jsonl(path, ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"id": i, "answer": "a"}) + "\n" for i in ids), encoding="utf-8")
    return path


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "OUT", tmp_path)
    monkeypatch.setenv(hub.RUNS_REPO_ENV, "team/mmcqa-runs")
    return tmp_path


class FakeApi:
    """Records the commit; the Hub holds `remote` (path in repo -> local file with the Hub content)."""

    remote: dict = {}
    commits: list = []

    def __init__(self, token=None):
        pass

    def list_repo_files(self, repo, repo_type):
        return list(self.remote)

    def create_commit(self, repo, ops, repo_type, commit_message):
        self.commits.append(([op.path_in_repo for op in ops], commit_message))
        return type("Info", (), {"commit_url": "url"})()


@pytest.fixture
def fake_hub(monkeypatch):
    FakeApi.remote, FakeApi.commits = {}, []
    monkeypatch.setattr(hub, "HfApi", FakeApi)
    monkeypatch.setattr(hub, "hf_hub_download", lambda repo, path, **kw: FakeApi.remote[path])
    return FakeApi


def test_repo_path_is_relative_to_out(out):
    assert hub.repo_path(out / "preds" / "x.jsonl") == "preds/x.jsonl"


@pytest.mark.parametrize("rel", ["data/qa/dev.jsonl", "x.jsonl", "preds"])
def test_repo_path_refuses_other_folders(out, rel):
    with pytest.raises(ValueError):
        hub.repo_path(out / rel)


def test_expand_adds_meta_and_scores_of_a_preds_file(out):
    preds = _write_jsonl(out / "preds" / "t2_text_dev_en_m_p.jsonl", ["a"])
    data.meta_path(preds).write_text("{}")
    _write_jsonl(data.scores_path(preds), ["a"])

    names = [p.name for p in hub.expand([preds])]

    assert names == ["t2_text_dev_en_m_p.jsonl", "t2_text_dev_en_m_p.meta.json", "t2_text_dev_en_m_p.scores.jsonl"]


def test_expand_folder_lists_files_once(out):
    preds = _write_jsonl(out / "preds" / "a.jsonl", ["a"])
    (out / "preds" / ".DS_Store").write_text("")

    assert hub.expand([out / "preds", preds]) == [preds]


def test_expand_skips_missing_output_folder_but_not_missing_file(out):
    preds = _write_jsonl(out / "preds" / "a.jsonl", ["a"])

    assert hub.expand([out / "preds", out / "asr"]) == [preds]
    with pytest.raises(FileNotFoundError):
        hub.expand([out / "preds" / "missing.jsonl"])


def test_push_sends_one_commit(out, fake_hub):
    preds = _write_jsonl(out / "preds" / "t2_text_dev_en_m_p.jsonl", ["a"])
    data.meta_path(preds).write_text("{}")

    hub.push([preds])

    paths, message = fake_hub.commits[0]
    assert paths == ["preds/t2_text_dev_en_m_p.jsonl", "preds/t2_text_dev_en_m_p.meta.json"]
    assert message == "add t2_text_dev_en_m_p"


def test_push_stops_when_hub_file_has_more_ids(out, fake_hub, tmp_path):
    preds = _write_jsonl(out / "preds" / "p.jsonl", ["a"])
    fake_hub.remote["preds/p.jsonl"] = _write_jsonl(tmp_path / "hub" / "p.jsonl", ["a", "b"])

    with pytest.raises(ValueError, match="1 ids"):
        hub.push([preds])
    assert not fake_hub.commits

    hub.push([preds], force=True)
    assert fake_hub.commits


def test_push_allows_a_superset_of_the_hub_file(out, fake_hub, tmp_path):
    preds = _write_jsonl(out / "preds" / "p.jsonl", ["a", "b"])
    fake_hub.remote["preds/p.jsonl"] = _write_jsonl(tmp_path / "hub" / "p.jsonl", ["a"])

    hub.push([preds])

    assert fake_hub.commits


def test_adapter_repo_is_in_the_runs_repo_org(out):
    assert hub.adapter_repo("lora_r16") == "team/mmcqa-lora_r16"


def test_runs_repo_must_be_set(monkeypatch):
    monkeypatch.delenv(hub.RUNS_REPO_ENV, raising=False)
    with pytest.raises(RuntimeError, match=hub.RUNS_REPO_ENV):
        hub.runs_repo()
