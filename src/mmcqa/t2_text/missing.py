"""What the viewer (app/streamlit_app.py) needs and this machine lacks, and one call that downloads all of it.

`find(task)` lists the missing pieces by category (a category with nothing missing is left out):

- Settings: HF_TOKEN and the runs repo of the task are not in .env, so nothing below can be downloaded.
- Data: the dev questions, images and (Task 1) audio, from QCRI/MMCQA-SemEval27 (scripts/download_data.py).
- Runs: dev preds files that are in the runs repo of the task on the Hub but not in preds/.
- Scores: runs without their .scores.jsonl (the Hub copy has it; otherwise `make reproduce` writes it).
- Models: the LoRA adapters on the Hub (model repos `<owner>/mmcqa-<name>`) that models/ lacks, and the base VLM
  (from the Hugging Face cache) for the Chat page.

`fetch(task)` downloads what it can of that list; the caller shows the errors it returns.
"""

from __future__ import annotations

import os
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download, try_to_load_from_cache

from mmcqa.common import data, hub
from mmcqa.t2_text import chat
from mmcqa.t2_text.viewer import NOT_RUNS

SPLIT = "dev"  # the only split with gold answers
PREDS_PATTERNS = {1: f"preds/t1_speech_*_{SPLIT}_*", 2: f"preds/t2_text_{SPLIT}_*"}  # in the runs repo, under OUT
DATA_TASK = {1: "sqa", 2: "qa"}  # download_data.py --task; sqa also fetches the qa questions
DATA_KINDS = {1: ("qa", "sqa"), 2: ("qa",)}


def settings_missing(task: int) -> list[str]:
    items = []
    if not os.environ.get("HF_TOKEN"):
        items.append("`HF_TOKEN` in .env (the dataset is gated)")
    try:
        hub.runs_repo(task)
    except RuntimeError:
        items.append(f"`{hub.task_env(task)}` in .env (the runs repo: runs and adapters come from it)")
    return items


def data_missing(task: int) -> list[str]:
    items = []
    for kind in DATA_KINDS[task]:
        if not data.split_path(kind, SPLIT).exists():
            items.append(f"{SPLIT} {kind} data (questions, images{', audio' if kind == 'sqa' else ''})")
            continue
        for key, report in data.check_media(data.load_split(kind, SPLIT)).items():
            if report["missing"]:
                items.append(f"{report['missing']} of {report['total']} {SPLIT} {key.removesuffix('_path')} files")
    return items


def hub_preds(task: int) -> list[str] | None:
    """Every file of the task's runs repo, or None when the repo is not set or not reachable."""
    try:
        repo = hub.runs_repo(task)
        files = HfApi(token=os.environ.get("HF_TOKEN") or None).list_repo_files(repo, repo_type="dataset")
    except (RuntimeError, OSError):  # not set; no network, no access or no such repo (HTTP errors are OSErrors)
        return None
    return files


def hub_adapters() -> list[str] | None:
    """Names of the LoRA adapters on the Hub (model repos `<owner>/mmcqa-<name>`), or None when it is not reachable."""
    try:
        owner = hub.runs_repo(2).split("/")[0]
        repos = HfApi(token=os.environ.get("HF_TOKEN") or None).list_models(author=owner, search="mmcqa-")
        return sorted(repo.id.split("/mmcqa-", 1)[1] for repo in repos if "/mmcqa-" in repo.id)
    except (RuntimeError, OSError):  # not set; no network, no access (HTTP errors are OSErrors)
        return None


def _scored_or_coming(preds_file: str, local: set[str], on_hub: set[str]) -> bool:
    """Has the run its scores here, or does the download of a run that is not here bring them?"""
    if data.scores_path(data.OUT / preds_file).exists():
        return True
    return preds_file not in local and data.scores_path(Path(preds_file)).as_posix() in on_hub


def runs_missing(task: int, on_hub: list[str] | None) -> tuple[list[str], list[str]]:
    """(runs on the Hub but not in preds/, runs without a .scores.jsonl here that the download would not bring)."""
    local = {p.relative_to(data.OUT).as_posix() for p in data.OUT.glob(PREDS_PATTERNS[task])}
    on_hub = {f for f in on_hub or [] if fnmatch(f, PREDS_PATTERNS[task])}
    files = local | on_hub
    preds = sorted(f for f in files if f.endswith(".jsonl") and not f.endswith(NOT_RUNS))
    not_local = [hub.run_name(f) for f in preds if f not in local]
    unscored = [hub.run_name(f) for f in preds if not _scored_or_coming(f, local, on_hub)]
    return not_local, unscored


def adapters_missing(on_hub: list[str] | None) -> list[str]:
    """Adapters of the Hub that models/ lacks (`on_hub` is hub_adapters(); None: the Hub was not asked)."""
    local = chat.local_adapters()
    return [name for name in on_hub or [] if name not in local]


def base_model_missing() -> bool:
    return not isinstance(try_to_load_from_cache(chat.BASE_MODEL, "config.json"), str)


def models_missing(adapters_on_hub: list[str] | None) -> list[str]:
    items = [f"adapter `{name}` (models/, about 130 MB)" for name in adapters_missing(adapters_on_hub)]
    if base_model_missing():
        items.append(f"base model `{chat.BASE_MODEL}` (Hugging Face cache, about 9 GB)")
    return items


def find(task: int, on_hub: list[str] | None = None, adapters_on_hub: list[str] | None = None) -> dict[str, list[str]]:
    """Category -> what is missing for `task`; `on_hub` is hub_preds(task), `adapters_on_hub` hub_adapters()."""
    not_local, unscored = runs_missing(task, on_hub)
    found = {
        "Settings": settings_missing(task),
        "Data": data_missing(task),
        "Runs": not_local,
        "Scores": unscored,
        "Models": models_missing(adapters_on_hub),
    }
    return {category: items for category, items in found.items() if items}


def download_data(task: int) -> None:
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is not set (put it into .env and restart the app)")
    script = data.REPO / "scripts" / "download_data.py"
    done = subprocess.run(
        [sys.executable, str(script), SPLIT, "--task", DATA_TASK[task]], capture_output=True, text=True
    )
    if done.returncode:
        raise RuntimeError(done.stderr[-500:])


def fetch(task: int, missing: dict[str, list[str]], adapters_on_hub: list[str] | None = None) -> list[str]:
    """Downloads what `missing` (from find) lists. Returns one line per step that failed; the others still run."""
    token = os.environ.get("HF_TOKEN") or None
    steps = []
    if "Data" in missing:
        steps.append(("Data", lambda: download_data(task)))
    if "Runs" in missing or "Scores" in missing:  # one pull brings the preds, their .meta.json and .scores.jsonl
        steps.append(("Runs", lambda: hub.pull([PREDS_PATTERNS[task]], tasks=(task,))))
    for name in adapters_missing(adapters_on_hub) if "Models" in missing else []:
        steps.append((f"Adapter {name}", lambda name=name: hub.pull_adapter(name)))
    if "Models" in missing and base_model_missing():
        steps.append(("Base model", lambda: snapshot_download(chat.BASE_MODEL, token=token)))
    errors = []
    for name, step in steps:
        try:
            step()
        except (RuntimeError, ValueError, OSError) as err:  # unset variable, bad name, no access, no network
            errors.append(f"{name}: {err}")
    return errors
