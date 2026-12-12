"""Run outputs and LoRA adapters on the Hugging Face Hub, in private repos of the team's HF organization.

- Runs repo (a dataset repo, id in HF_RUNS_REPO, e.g. `<org>/mmcqa-runs`): `preds/` (with the `.meta.json` and
  `.scores.jsonl` files next to each preds file), `asr/` and `index/`, at the same paths as under MMCQA_OUT. Every
  upload is a commit, so the older versions of a file stay in the repo history.
- One model repo per LoRA adapter: `<org>/mmcqa-<name>` (the naming of models/README.md), the `models/<name>/`
  folder without `checkpoints/`.

Needs HF_TOKEN with write access to the organization for uploads (read access is enough to download).
"""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError

from mmcqa.common.data import OUT, adapter_path, load_jsonl, meta_path, scores_path

RUNS_REPO_ENV = "HF_RUNS_REPO"
SYNCED_DIRS = ("preds", "asr", "index")  # folders under MMCQA_OUT that live in the runs repo
DEFAULT_PULL = ("preds/*", "asr/*")  # index/ is large and only needed by retrieval runs: pull it on request


def runs_repo() -> str:
    """The runs dataset repo id, from HF_RUNS_REPO (.env, a Kaggle/Colab secret or a Space variable)."""
    repo = os.environ.get(RUNS_REPO_ENV, "").strip()
    if not repo:
        raise RuntimeError(f"{RUNS_REPO_ENV} is not set: put e.g. {RUNS_REPO_ENV}=<org>/mmcqa-runs into .env")
    return repo


def adapter_repo(name: str) -> str:
    """`<org>/mmcqa-<name>`: the model repo of a LoRA adapter, in the organization of the runs repo."""
    adapter_path(name)  # checks the name
    return f"{runs_repo().split('/')[0]}/mmcqa-{name}"


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or None  # None: huggingface_hub falls back to `hf auth login`


def repo_path(path: str | Path) -> str:
    """Path of a local output file in the runs repo: relative to MMCQA_OUT, under preds/, asr/ or index/."""
    path = Path(path).resolve()
    try:
        rel = path.relative_to(OUT.resolve())
    except ValueError:
        raise ValueError(f"{path} is not under MMCQA_OUT ({OUT})") from None
    if rel.parts[0] not in SYNCED_DIRS or len(rel.parts) < 2:
        raise ValueError(f"{rel}: only files in {', '.join(SYNCED_DIRS)}/ go to the runs repo")
    return rel.as_posix()


def expand(paths: list[str | Path]) -> list[Path]:
    """Files to upload: folders become their files; a preds .jsonl brings its .meta.json and .scores.jsonl.

    A missing folder of SYNCED_DIRS is skipped with a note (asr/ exists only for Task 1); a missing file raises."""
    files: list[Path] = []
    for path in map(Path, paths):
        if not path.exists() and path.name in SYNCED_DIRS:
            print(f"skip {path}: no such folder")
        elif path.is_dir():
            files += sorted(p for p in path.rglob("*") if p.is_file() and not p.name.startswith("."))
        elif path.is_file():
            files.append(path)
            if path.suffix == ".jsonl" and not path.name.endswith(".scores.jsonl"):
                files += [p for p in (meta_path(path), scores_path(path)) if p.is_file()]
        else:
            raise FileNotFoundError(path)
    return list(dict.fromkeys(files))  # keeps order, drops repeats


def run_name(path: str | Path) -> str:
    """File name without the preds / meta / scores suffix: the run that a file belongs to."""
    name = Path(path).name
    for suffix in (".scores.jsonl", ".meta.json", ".jsonl"):
        if name.endswith(suffix):
            return name.removesuffix(suffix)
    return name


def lost_ids(local_file: Path, remote_file: Path) -> set[str]:
    """Ids of the Hub copy of a jsonl file that the local copy lacks (they would be lost by the upload)."""
    return {r["id"] for r in load_jsonl(remote_file)} - {r["id"] for r in load_jsonl(local_file)}


def _check_no_lost_rows(api: HfApi, repo: str, files: dict[str, Path]) -> None:
    """Raises before an upload that would replace a Hub jsonl file by one with fewer ids (e.g. n=200 over 1,000)."""
    on_hub = set(api.list_repo_files(repo, repo_type="dataset"))
    for path_in_repo, local in files.items():
        if local.suffix != ".jsonl" or path_in_repo not in on_hub:
            continue
        try:
            remote = Path(hf_hub_download(repo, path_in_repo, repo_type="dataset", token=_token()))
        except EntryNotFoundError:
            continue
        lost = lost_ids(local, remote)
        if lost:
            raise ValueError(
                f"{path_in_repo}: the Hub copy has {len(lost)} ids that the local file lacks. "
                "Pull it first (scripts/hub_sync.py pull), or push with --force to replace it anyway."
            )


def push(paths: list[str | Path], message: str | None = None, force: bool = False) -> str:
    """Uploads output files (and their meta/scores files) to the runs repo in one commit. Returns the commit url."""
    repo = runs_repo()
    files = {repo_path(p): p for p in expand(paths)}
    if not files:
        raise ValueError("nothing to upload")
    api = HfApi(token=_token())
    if not force:
        _check_no_lost_rows(api, repo, files)
    ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(v)) for k, v in files.items()]
    names = sorted({run_name(k) for k in files})
    info = api.create_commit(repo, ops, repo_type="dataset", commit_message=message or "add " + ", ".join(names)[:200])
    return info.commit_url


def pull(patterns: list[str] | tuple[str, ...] = DEFAULT_PULL) -> Path:
    """Downloads the files of the runs repo that match `patterns` (e.g. "preds/t2_text_dev_*") into MMCQA_OUT.

    A local file that differs from the Hub copy is replaced by the Hub copy."""
    snapshot_download(runs_repo(), repo_type="dataset", allow_patterns=list(patterns), local_dir=OUT, token=_token())
    return OUT


def push_adapter(name: str) -> str:
    """Uploads models/<name>/ (without checkpoints/) to its own private model repo. Returns the commit url."""
    folder = adapter_path(name)
    if not (folder / "adapter_config.json").is_file():
        raise FileNotFoundError(f"{folder} has no adapter_config.json: train it first (scripts/train_lora.py)")
    repo = adapter_repo(name)
    api = HfApi(token=_token())
    api.create_repo(repo, private=True, exist_ok=True)
    info = api.upload_folder(
        repo_id=repo, folder_path=folder, ignore_patterns=["checkpoints/*"], commit_message=f"add adapter {name}"
    )
    return info.commit_url


def pull_adapter(name: str) -> Path:
    """Downloads a LoRA adapter from the Hub into models/<name>/, where run_vlm.py --adapter looks."""
    folder = adapter_path(name)
    snapshot_download(adapter_repo(name), local_dir=folder, token=_token())
    return folder
