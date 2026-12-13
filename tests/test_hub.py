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
    for task in hub.TASKS:  # the developer's .env may set these; the tests must not depend on it
        monkeypatch.delenv(hub.task_env(task), raising=False)
    return tmp_path


class FakeApi:
    """Records the commit; the Hub holds `remote` (path in repo -> local file with the Hub content)."""

    remote: dict = {}
    commits: list = []
    repos: list = []

    def __init__(self, token=None):
        pass

    def list_repo_files(self, repo, repo_type):
        return list(self.remote)

    def create_commit(self, repo, ops, repo_type, commit_message):
        self.commits.append(([op.path_in_repo for op in ops], commit_message))
        self.repos.append(repo)
        return type("Info", (), {"commit_url": "url"})()


@pytest.fixture
def fake_hub(monkeypatch):
    FakeApi.remote, FakeApi.commits, FakeApi.repos = {}, [], []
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
    preds = _write_jsonl(out / "preds" / "t2_text_p.jsonl", ["a"])
    fake_hub.remote["preds/t2_text_p.jsonl"] = _write_jsonl(tmp_path / "hub" / "t2_text_p.jsonl", ["a", "b"])

    with pytest.raises(ValueError, match="1 ids"):
        hub.push([preds])
    assert not fake_hub.commits

    hub.push([preds], force=True)
    assert fake_hub.commits


def test_push_allows_a_superset_of_the_hub_file(out, fake_hub, tmp_path):
    preds = _write_jsonl(out / "preds" / "t2_text_p.jsonl", ["a", "b"])
    fake_hub.remote["preds/t2_text_p.jsonl"] = _write_jsonl(tmp_path / "hub" / "t2_text_p.jsonl", ["a"])

    hub.push([preds])

    assert fake_hub.commits


def test_adapter_repo_is_in_the_runs_repo_org(out):
    assert hub.adapter_repo("lora_r16") == "team/mmcqa-lora_r16"


def test_runs_repo_must_be_set(monkeypatch):
    for name in (hub.RUNS_REPO_ENV, hub.task_env(1), hub.task_env(2)):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="HF_RUNS_REPO_TASK1"):
        hub.runs_repo(1)
    with pytest.raises(RuntimeError, match="no runs repo"):
        hub.pull_repos()


def test_task_variable_beats_the_single_repo(out, monkeypatch):
    monkeypatch.setenv(hub.task_env(1), "yaryna/mmcqa-runs")

    assert (hub.runs_repo(1), hub.runs_repo(2)) == ("yaryna/mmcqa-runs", "team/mmcqa-runs")


def test_pull_reads_both_task_repos(out, monkeypatch):
    pulled = []
    monkeypatch.setattr(hub, "snapshot_download", lambda repo, **kwargs: pulled.append(repo))
    hub.pull()
    monkeypatch.setenv(hub.task_env(1), "yaryna/mmcqa-runs")
    hub.pull()
    hub.pull(tasks=(2,))
    assert pulled == ["team/mmcqa-runs", "yaryna/mmcqa-runs", "team/mmcqa-runs", "team/mmcqa-runs"]


def test_push_sends_each_file_to_the_repo_of_its_task(out, fake_hub, monkeypatch):
    monkeypatch.setenv(hub.task_env(1), "yaryna/mmcqa-runs")
    monkeypatch.setenv(hub.task_env(2), "maryna/mmcqa-runs")
    t1 = _write_jsonl(out / "preds" / "t1_speech_cascade_dev_en_m_p.jsonl", ["a"])
    t2 = _write_jsonl(out / "preds" / "t2_text_dev_en_m_p.jsonl", ["a"])

    hub.push([out / "preds"])

    assert dict(zip(fake_hub.repos, (c[0] for c in fake_hub.commits), strict=True)) == {
        "yaryna/mmcqa-runs": ["preds/t1_speech_cascade_dev_en_m_p.jsonl"],
        "maryna/mmcqa-runs": ["preds/t2_text_dev_en_m_p.jsonl"],
    }
    assert t1.exists() and t2.exists()


def test_task_of_refuses_unknown_files():
    assert [hub.task_of(p) for p in ("preds/t1_speech_x.jsonl", "asr/dev_en_w.jsonl", "index/e.npy")] == [1, 1, 2]
    with pytest.raises(ValueError, match="which task"):
        hub.task_of("preds/x.jsonl")
