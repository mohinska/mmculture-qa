"""Paths, jsonl helpers and dataset loading for MMCultureQA (SemEval-2027).

Paths come from .env (copy .env.example).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import random
import re
import subprocess
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------- paths

REPO = Path(__file__).resolve().parents[3]  # src/mmcqa/common/data.py -> repo root (needs `pip install -e .`)
load_dotenv(REPO / ".env")

ROOT = Path(os.environ.get("MMCQA_ROOT") or REPO).expanduser()  # folder with data/ (default: repo)
OUT = Path(os.environ.get("MMCQA_OUT") or ROOT).expanduser()  # where asr/ and preds/ go

DATA = ROOT / "data"
ASR_DIR = OUT / "asr"
PREDS_DIR = OUT / "preds"
MODELS_DIR = OUT / "models"  # fine-tuned adapters (gitignored)
INDEX_DIR = OUT / "index"  # image embeddings for retrieval (gitignored), scripts/build_image_index.py
WIKI_KB = INDEX_DIR / "wiki_kb.jsonl"  # Wikipedia summaries for Task 2 prompts, scripts/build_wiki_kb.py
RESULTS_DIR = REPO / "results"  # committed to git; one subfolder per task, see results/README.md
RESULT_TASKS = ("t1_speech_cascade", "t1_speech_e2e", "t2_text")  # preds file names start with one of these

LANG = "en"
REGION = "mena"
TASKS = ("qa", "sqa")  # sqa = Task 1 Spoken VQA, qa = Task 2 Textual VQA
SPLITS = ("train", "dev", "devtest", "test")


def split_path(task: str, split: str) -> Path:
    return DATA / task / REGION / f"{split}_{LANG}.jsonl"


def asr_path(split: str, model: str) -> Path:
    return ASR_DIR / f"{split}_{LANG}_{model}.jsonl"


def preds_path(task: str, split: str, model: str, prompt_id: str) -> Path:
    """task: "t1_speech_cascade" | "t1_speech_e2e" | "t2_text"."""
    return PREDS_DIR / f"{task}_{split}_{LANG}_{model}_{prompt_id}.jsonl"


def adapter_path(name: str) -> Path:
    """models/<name>/: a LoRA adapter with its processor, written by scripts/train_lora.py."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"adapter name {name!r}: use only letters, digits, _ and - (it becomes part of file names)")
    return MODELS_DIR / name


def index_path(split: str, embed_model: str) -> Path:
    """index/<split>_<model>.npz: image embeddings of a split (ids + vectors), for retrieval in Task 2 prompts."""
    return INDEX_DIR / f"{split}_{embed_model.split('/')[-1]}.npz"


def result_path(preds_file: str | Path) -> Path:
    """results/<task>/<preds name>.json: the metrics file that evaluate() writes for a preds file."""
    stem = Path(preds_file).name.removesuffix(".jsonl")
    task = next((t for t in RESULT_TASKS if stem.startswith(t + "_")), None)
    if task is None:
        raise ValueError(f"{stem}: preds file name must start with one of {RESULT_TASKS}")
    return RESULTS_DIR / task / f"{stem}.json"


def meta_path(preds_file: str | Path) -> Path:
    """<preds name>.meta.json next to the preds file: the settings of the run that wrote it."""
    return Path(preds_file).with_suffix(".meta.json")


def scores_path(preds_file: str | Path) -> Path:
    """<preds name>.scores.jsonl next to the preds file: per-example scores written by metrics.evaluate()."""
    return Path(preds_file).with_suffix(".scores.jsonl")


# ---------------------------------------------------------------- jsonl


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def require_answers(rows: list[dict], path: str | Path) -> None:
    """Preds files must use the key `answer`. A row with answer None or "" is an empty answer."""
    if rows and not any("answer" in r for r in rows):
        raise ValueError(
            f"{path}: no row has an `answer` key; this is the old `pred` format. "
            'Rename the key: each row must be {"id", "answer", "lang"}'
        )


def save_jsonl(rows: list[dict], path: str | Path, append: bool = False) -> None:
    """append=True: write after every batch so a crash does not lose results."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- run settings


def git_commit() -> str | None:
    """Short hash of the repo HEAD, or None outside git (e.g. a Kaggle copy without .git)."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True)
    except OSError:
        return None
    return out.stdout.strip() or None


def save_run_meta(preds_file: str | Path, settings: dict, n_done: int = 0) -> dict:
    """Writes <preds name>.meta.json, or checks it when resuming. Returns the meta dict.

    settings: everything that changes the answers (model id, prompt id, max_new_tokens, dtype, 4-bit, ...).
    A resume with other settings raises, so a 4-bit and an fp16 run never end up in one preds file.
    n_done: rows already in the preds file; > 0 without a meta file means those rows' settings are unknown.
    """
    path = meta_path(preds_file)
    if path.exists():
        meta = json.loads(path.read_text(encoding="utf-8"))
        changed = {k: (meta["settings"].get(k), v) for k, v in settings.items() if meta["settings"].get(k) != v}
        if changed:
            raise ValueError(
                f"{Path(preds_file).name} was written with other settings (old, new): {changed}. "
                "Use another model/prompt name for this run."
            )
        return meta
    meta = {"settings": settings, "git_commit": git_commit(), "date": dt.date.today().isoformat()}
    if n_done:
        meta["rows_before_meta"] = n_done  # written by an older script: settings of these rows not recorded
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


# ---------------------------------------------------------------- data


def _resolve(rel: str) -> Path:
    """jsonl stores media as "images/<id>.jpg"; HF zips unpack under data/archives/."""
    p = Path(rel)
    if p.is_absolute():
        return p
    for base in (DATA, DATA / "archives"):
        if (base / p).exists():
            return base / p
    return DATA / "archives" / p


def load_split(task: str = "qa", split: str = "dev", n: int | None = None, seed: int = 0) -> list[dict]:
    """task: "qa" | "sqa". Returns dataset rows with absolute image_path / audio_path.

    n: random subset with a fixed seed. Sampling is done over sorted ids,
    so qa and sqa give the same subset for the same (split, n, seed).
    """
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    path = split_path(task, split)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Check MMCQA_ROOT in .env")

    rows = load_jsonl(path)
    for i, row in enumerate(rows):
        row["row_idx"] = i
        row.setdefault("lang", LANG)
        row.setdefault("split", split)
        if "image" in row:
            row["image_path"] = str(_resolve(row["image"]))
        if "audio" in row:
            row["audio_path"] = str(_resolve(row["audio"]))

    if n is not None:
        ids = sorted({row["id"] for row in rows})
        if n < len(ids):
            keep = set(random.Random(seed).sample(ids, n))
            rows = [row for row in rows if row["id"] in keep]
    return rows


def check_ids(rows: list[dict]) -> dict:
    """Is `id` a unique key? (It is the image SHA-256, one image may have several questions.)"""
    ids = [row["id"] for row in rows]
    n_unique = len(set(ids))
    return {"rows": len(ids), "unique_ids": n_unique, "duplicates": len(ids) - n_unique}


def check_media(rows: list[dict]) -> dict:
    """Counts missing or empty image/audio files. Returns a few examples of missing paths."""
    report = {}
    for key in ("image_path", "audio_path"):
        paths = [row[key] for row in rows if key in row]
        if not paths:
            continue
        bad = [p for p in paths if not os.path.isfile(p) or os.path.getsize(p) == 0]
        report[key] = {"total": len(paths), "missing": len(bad), "examples": bad[:3]}
    return report


def require_media(rows: list[dict]) -> None:
    """Raises before a long run if any image or audio file of `rows` is missing or empty."""
    report = check_media(rows)
    missing = sum(r["missing"] for r in report.values())
    if missing:
        examples = [p for r in report.values() for p in r["examples"]]
        raise FileNotFoundError(
            f"{missing} media files missing or empty, e.g. {examples}. Run scripts/download_data.py"
        )
