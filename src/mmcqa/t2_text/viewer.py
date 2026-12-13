"""Data for the Task 2 predictions viewer (app/streamlit_app.py).

Joins the gold rows of a split with the answers of several runs and their per-example BERTScore F1. The scores are
read from <preds name>.scores.jsonl, which metrics.evaluate() writes (`make reproduce`), so nothing is scored here.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mmcqa.common.data import LANG, check_ids, load_jsonl, load_split, preds_path, require_answers, scores_path

TASK = "t2_text"
NOT_RUNS = (".scores.jsonl", ".candidates.jsonl")  # jsonl files next to a preds file that are not runs
GOLD_FIELDS = ("id", "question", "answer", "image_path", "country", "category", "subcategory")


def answer_col(run: str) -> str:
    return f"{run} answer"


def f1_col(run: str) -> str:
    return f"{run} f1"


def list_runs(split: str = "dev") -> dict[str, Path]:
    """Run name (<model>_<prompt_id>) -> preds file, for every Task 2 preds file of `split`, sorted by name."""
    pattern = preds_path(TASK, split, "*", "*")
    prefix = f"{TASK}_{split}_{LANG}_"
    files = [p for p in pattern.parent.glob(pattern.name) if not p.name.endswith(NOT_RUNS)]
    return {p.name.removesuffix(".jsonl").removeprefix(prefix): p for p in sorted(files)}


def load_run(preds_file: str | Path) -> pd.DataFrame:
    """One run as a table with columns id, answer, f1. Raises if its scores are missing or out of date."""
    preds_file = Path(preds_file)
    rows = load_jsonl(preds_file)
    require_answers(rows, preds_file)
    preds = pd.DataFrame([{"id": r["id"], "answer": r.get("answer") or ""} for r in rows])

    scores_file = scores_path(preds_file)
    if not scores_file.exists():
        raise FileNotFoundError(f"{scores_file.name} not found: score the run with `make reproduce PREDS={preds_file}`")
    scores = pd.DataFrame(load_jsonl(scores_file))[["id", "f1"]]
    if set(scores["id"]) != set(preds["id"]):  # preds resumed or extended after scoring
        raise ValueError(f"{scores_file.name} has other ids than {preds_file.name}: score it again with make reproduce")
    return preds.merge(scores, on="id", validate="one_to_one")


def build_table(split: str, runs: dict[str, Path]) -> pd.DataFrame:
    """Gold rows of `split` with an answer and an f1 column per run, for the ids that every run answered.

    Gold columns: id, question, gold, image_path, and country / category / subcategory where the split has them."""
    rows = load_split("qa", split)
    if check_ids(rows)["duplicates"]:
        raise ValueError(f"ids in the `{split}` split are not unique: the viewer joins runs by id")
    gold = pd.DataFrame(rows)
    if "answer" not in gold:
        raise ValueError(f"the `{split}` split has no gold answers; use dev")
    table = gold[[c for c in GOLD_FIELDS if c in gold]].rename(columns={"answer": "gold"})
    for run, preds_file in runs.items():
        run_rows = load_run(preds_file).rename(columns={"answer": answer_col(run), "f1": f1_col(run)})
        table = table.merge(run_rows, on="id", validate="one_to_one")  # inner join: ids answered by every run
    return table.reset_index(drop=True)
