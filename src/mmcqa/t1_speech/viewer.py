"""Data for the Task 1 pages of the viewer (app/streamlit_app.py): spoken-VQA runs with their ASR transcripts.

Same join as the Task 2 viewer (gold rows + the answer and BERTScore F1 of each run, read from the preds and
.scores.jsonl files, nothing is scored here); a cascade run also gets the transcript the VLM was asked and its WER,
read from the asr/ file named in the run's .meta.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mmcqa.common.data import LANG, asr_path, load_jsonl, load_split, meta_path, preds_path, split_path
from mmcqa.t2_text import viewer as text_viewer

KINDS = {"cascade": "t1_speech_cascade", "e2e": "t1_speech_e2e"}


def transcript_col(run: str) -> str:
    return f"{run} transcript"


def wer_col(run: str) -> str:
    return f"{run} wer"


def list_runs(split: str = "dev") -> dict[str, Path]:
    """Run name -> preds file for every Task 1 run of `split`: `cascade_<model>_<prompt>` or `e2e_<model>_<prompt>`."""
    runs = {}
    for kind, task in KINDS.items():
        pattern = preds_path(task, split, "*", "*")
        prefix = f"{task}_{split}_{LANG}_"
        for path in sorted(pattern.parent.glob(pattern.name)):
            if not path.name.endswith(text_viewer.NOT_RUNS):
                runs[f"{kind}_{path.name.removesuffix('.jsonl').removeprefix(prefix)}"] = path
    return runs


def transcripts(preds_file: Path, split: str) -> pd.DataFrame | None:
    """Columns id, transcript, wer of the ASR run behind a cascade run, or None (end-to-end run, file missing)."""
    meta = meta_path(preds_file)
    asr = json.loads(meta.read_text(encoding="utf-8"))["settings"].get("asr") if meta.is_file() else None
    if not asr or not asr_path(split, asr).is_file():
        return None
    records = load_jsonl(asr_path(split, asr))
    rows = [{"id": r["id"], "transcript": r["transcript"], "wer": r.get("wer")} for r in records]
    return pd.DataFrame(rows).drop_duplicates("id")


def build_table(split: str, runs: dict[str, Path]) -> pd.DataFrame:
    """The Task 2 table (gold, answer and F1 per run) plus a transcript and a WER column per cascade run."""
    table = text_viewer.build_table(split, runs)
    for run, preds_file in runs.items():
        asr = transcripts(preds_file, split)
        if asr is not None:
            asr = asr.rename(columns={"transcript": transcript_col(run), "wer": wer_col(run)})
            table = table.merge(asr, on="id", how="left", validate="one_to_one")
    return table


def audio_paths(split: str = "dev") -> dict[str, str]:
    """Example id -> spoken question file, empty when the sqa split is not on this machine."""
    if not split_path("sqa", split).exists():
        return {}
    return {row["id"]: row["audio_path"] for row in load_split("sqa", split) if "audio_path" in row}
