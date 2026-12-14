"""T1_Speech: ASR, cascade inputs and speech-vs-text analysis."""

from __future__ import annotations

import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from mmcqa.common.data import (
    LANG,
    RESULTS_DIR,
    asr_path,
    load_jsonl,
    load_split,
    save_jsonl,
    save_run_meta,
    split_path,
)
from mmcqa.common.metrics import normalize, wer, wer_one
from mmcqa.t2_text.prompts import GOLD_STYLE, OFFICIAL

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

ASR_MODELS = {
    "whisper-large-v3-turbo": {
        "mlx": "mlx-community/whisper-large-v3-turbo",
        "ct2": "large-v3-turbo",
        "hf": "openai/whisper-large-v3-turbo",
    },
    "whisper-large-v3": {
        "mlx": "mlx-community/whisper-large-v3-mlx",
        "ct2": "large-v3",
        "hf": "openai/whisper-large-v3",
    },
    "whisper-medium.en": {
        "mlx": "mlx-community/whisper-medium.en-mlx",
        "ct2": "medium.en",
        "hf": "openai/whisper-medium.en",
    },
    "whisper-small.en": {
        "mlx": "mlx-community/whisper-small.en-mlx",
        "ct2": "small.en",
        "hf": "openai/whisper-small.en",
    },
}
DEFAULT_ASR = "whisper-large-v3-turbo"
ASR_SHORT = {
    "whisper-large-v3-turbo": "whisperturbo",
    "whisper-large-v3": "whisperlarge",
    "whisper-medium.en": "whispermedium",
    "whisper-small.en": "whispersmall",
}
# End-to-end instructions for Qwen2.5-Omni: the question is the audio, so the prompt has no {question} slot.
E2E_PROMPTS = {
    "e2e_official": OFFICIAL,  # the official baseline instruction, with the spoken question
    "e2e_gold_style_v1": GOLD_STYLE.replace("\n\nQuestion: {question}", "\n\nThe question is spoken in the audio."),
}
# Proxies for real recorded test audio (dev and devtest are clean TTS).
AUGMENTS = {
    "noise10": {"snr_db": 10.0},  # white noise at 10 dB SNR
    "speed110": {"speed": 1.1},  # 10% faster; resampling also raises the pitch
}


def _has(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


def default_backend() -> str:
    """mlx on Apple Silicon, hf on a CUDA GPU, ct2 (faster-whisper) on CPU."""
    if sys.platform == "darwin" and platform.machine() == "arm64" and _has("mlx_whisper"):
        return "mlx"
    if _has("torch") and _has("transformers"):
        import torch

        if torch.cuda.is_available():
            return "hf"
    if _has("faster_whisper"):
        return "ct2"
    return "hf"


_hf_pipes: dict = {}


def _hf_pipe(repo: str):
    if repo not in _hf_pipes:
        import torch
        from transformers import pipeline

        cuda = torch.cuda.is_available()
        _hf_pipes[repo] = pipeline(
            "automatic-speech-recognition",
            model=repo,
            torch_dtype=torch.float16 if cuda else torch.float32,
            device="cuda:0" if cuda else "cpu",
        )
    return _hf_pipes[repo]


_ct2_models: dict = {}


def _ct2_model(repo: str):
    if repo not in _ct2_models:
        from faster_whisper import WhisperModel

        _ct2_models[repo] = WhisperModel(repo, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)
    return _ct2_models[repo]


def _load_16k(path: str):
    """Reads a wav file as float32 mono at 16 kHz."""
    from math import gcd

    import soundfile as sf
    from scipy.signal import resample_poly

    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != 16000:
        g = gcd(16000, rate)
        audio = resample_poly(audio, 16000 // g, rate // g).astype("float32")
    return audio


def augment(audio: np.ndarray, kind: str, seed: int) -> np.ndarray:
    """A 16 kHz clip with the AUGMENTS[kind] perturbation; seed fixes the noise, so a rerun gives the same clip."""
    import numpy as np

    params = AUGMENTS[kind]
    if "snr_db" in params:
        noise = np.random.default_rng(seed).standard_normal(len(audio)).astype("float32")
        scale = np.sqrt(np.mean(audio**2) / np.mean(noise**2) / 10 ** (params["snr_db"] / 10))
        return (audio + scale * noise).astype("float32")
    from fractions import Fraction

    from scipy.signal import resample_poly

    speed = Fraction(params["speed"]).limit_denominator(100)  # 1.1 -> 11/10: keep 10 of every 11 samples
    return resample_poly(audio, speed.denominator, speed.numerator).astype("float32")


def augmented_clips(rows: list[dict], kind: str, folder: Path) -> list[str]:
    """Writes each row's audio with the `kind` perturbation to folder/<id>_<row_idx>.wav; returns the paths in order."""
    import zlib

    import soundfile as sf

    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for row in rows:
        name = f"{row['id']}_{row['row_idx']}"
        path = folder / f"{name}.wav"
        sf.write(path, augment(_load_16k(row["audio_path"]), kind, seed=zlib.crc32(name.encode())), 16000)
        paths.append(str(path))
    return paths


def transcribe(
    audio_paths: list[str],
    model: str = DEFAULT_ASR,
    backend: str | None = None,
    initial_prompt: str | None = None,
    batch_size: int = 16,
) -> list[str]:
    """Audio files -> English transcripts, same order. Greedy decoding without temperature fallback.

    initial_prompt: context text for the decoder, e.g. a list of place names
    (mlx and ct2 backends only).
    """
    backend = backend or default_backend()
    repo = ASR_MODELS.get(model, {}).get(backend, model)

    if backend == "mlx":
        import mlx_whisper

        out = []
        for p in audio_paths:
            r = mlx_whisper.transcribe(
                p, path_or_hf_repo=repo, language="en", initial_prompt=initial_prompt, temperature=0.0, verbose=None
            )
            out.append(r["text"].strip())
        return out

    if backend == "ct2":
        m = _ct2_model(repo)
        out = []
        for p in audio_paths:
            segments, _ = m.transcribe(
                _load_16k(p), language="en", beam_size=1, temperature=0.0, initial_prompt=initial_prompt
            )
            out.append("".join(s.text for s in segments).strip())
        return out

    if backend == "hf":
        if initial_prompt:
            raise NotImplementedError("initial_prompt: use the mlx or ct2 backend")
        gen = {"num_beams": 1, "do_sample": False}
        if not repo.endswith(".en"):
            gen.update(language="en", task="transcribe")
        outputs = _hf_pipe(repo)(list(audio_paths), batch_size=batch_size, generate_kwargs=gen)
        return [o["text"].strip() for o in outputs]

    raise ValueError(f"backend must be 'mlx', 'ct2' or 'hf', got {backend!r}")


def _key(row: dict) -> tuple:
    return (row["id"], row.get("row_idx"))


def _row_wer(rec: dict, ref: str) -> float:
    """The `wer` stored by run_asr(), computed only when the row has none."""
    return rec["wer"] if "wer" in rec else wer_one(rec["transcript"], ref)


def wer_refs(split: str) -> dict:
    """(id, row_idx) -> text question from qa (the WER reference).

    Keyed by row, not id: id is the image hash, and one image can have several questions.
    """
    if not split_path("qa", split).exists():
        return {}
    return {_key(r): r["question"] for r in load_split("qa", split)}


def run_asr(
    split: str = "dev",
    model: str = DEFAULT_ASR,
    n: int | None = None,
    seed: int = 0,
    backend: str | None = None,
    initial_prompt: str | None = None,
    tag: str | None = None,
    batch_size: int = 16,
    augment: str | None = None,
) -> Path:
    """Transcribes the sqa split into asr/{split}_en_{tag or model}.jsonl.

    Resumable: rows already in the file are skipped, results are appended per batch.
    A run with initial_prompt or augment needs its own tag, e.g. "whisper-large-v3-turbo+names".
    augment: a key of AUGMENTS; the perturbed clips are written to asr/{split}_en_{tag}_audio/.
    The settings go to <asr name>.meta.json; resuming with another backend, prompt or augment raises.
    """
    if (initial_prompt or augment) and not tag:
        raise ValueError("initial_prompt and augment change the experiment: pass a tag, so it gets its own file")
    if augment and augment not in AUGMENTS:
        raise ValueError(f"augment must be one of {list(AUGMENTS)}, got {augment!r}")
    backend = backend or default_backend()
    rows = load_split("sqa", split, n=n, seed=seed)
    refs = wer_refs(split)
    out = asr_path(split, tag or model)
    done = {_key(r) for r in load_jsonl(out)} if out.exists() else set()
    todo = [r for r in rows if _key(r) not in done]
    settings = {"task": "asr", "model": model, "backend": backend, "initial_prompt": initial_prompt, "augment": augment}
    save_run_meta(out, settings, n_done=len(done))
    print(f"{out.name}: {len(rows)} rows, {len(done)} done, {len(todo)} to go")

    t0 = time.time()
    for i in range(0, len(todo), batch_size):
        batch = todo[i : i + batch_size]
        audio_paths = [r["audio_path"] for r in batch]
        if augment:
            audio_paths = augmented_clips(batch, augment, out.parent / f"{out.stem}_audio")
        texts = transcribe(
            audio_paths,
            model=model,
            backend=backend,
            initial_prompt=initial_prompt,
            batch_size=batch_size,
        )
        recs = []
        for r, t in zip(batch, texts, strict=True):
            rec = {
                "id": r["id"],
                "row_idx": r["row_idx"],
                "lang": LANG,
                "split": split,
                "model": tag or model,
                "backend": backend,
                "transcript": t,
            }
            if _key(r) in refs:
                rec["wer"] = round(wer_one(t, refs[_key(r)]), 4)
            recs.append(rec)
        save_jsonl(recs, out, append=True)
        k = i + len(batch)
        print(f"  {k}/{len(todo)}  {(time.time() - t0) / k:.2f}s per clip", end="\r")
    print()
    return out


def asr_summary(path: str | Path, split: str = "dev") -> dict:
    """Corpus and mean WER, share of perfect transcripts; writes results/asr/asr_<name>.json."""
    path = Path(path)
    recs = load_jsonl(path)
    refs = wer_refs(split)
    recs = [r for r in recs if _key(r) in refs]
    per = [_row_wer(r, refs[_key(r)]) for r in recs]
    summary = {
        "asr": path.name,
        "split": split,
        "n": len(recs),
        "wer_corpus": round(wer([r["transcript"] for r in recs], [refs[_key(r)] for r in recs]), 4),
        "wer_mean": round(sum(per) / max(len(per), 1), 4),
        "share_wer0": round(sum(w == 0 for w in per) / max(len(per), 1), 4),
        "share_wer_gt_0.25": round(sum(w > 0.25 for w in per) / max(len(per), 1), 4),
    }
    out = RESULTS_DIR / "asr" / f"asr_{path.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def cascade_inputs(
    asr_file: str | Path, split: str = "dev", n: int | None = None, seed: int = 0, allow_missing: bool = False
) -> list[dict]:
    """qa rows with `question` replaced by the transcript; the original is kept in `question_text`.

    n, seed: same subset as load_split, so the ids match the T2_Text run.
    On test (no qa file) the sqa rows are used and `question_text` is None.
    Raises if a row has no transcript, so the cascade never scores fewer ids than T2_Text;
    allow_missing=True skips those rows instead.
    """
    asr = {r["id"]: r["transcript"] for r in load_jsonl(asr_file)}
    base = load_split("qa" if split_path("qa", split).exists() else "sqa", split, n=n, seed=seed)
    missing = [r["id"] for r in base if r["id"] not in asr]
    if missing and not allow_missing:
        raise ValueError(
            f"{Path(asr_file).name}: {len(missing)} of {len(base)} ids have no transcript, e.g. {missing[:3]}. "
            "Finish the ASR run (scripts/run_asr.py, same --split and --n) or pass allow_missing=True"
        )
    return [{**r, "question_text": r.get("question"), "question": asr[r["id"]]} for r in base if r["id"] in asr]


WER_BINS = [
    (0.0, 0.0, "0"),
    (0.0, 0.1, "(0, .10]"),
    (0.1, 0.25, "(.10, .25]"),
    (0.25, 0.5, "(.25, .50]"),
    (0.5, float("inf"), "> .50"),
]


def wer_bin(w: float) -> str:
    """Name of the WER_BINS bin that w falls into."""
    if w == 0:
        return WER_BINS[0][2]
    for lo, hi, name in WER_BINS[1:]:
        if lo < w <= hi:
            return name
    return WER_BINS[-1][2]


def join_t1_t2(
    asr_file: str | Path, speech_preds: str | Path, text_preds: str | Path, split: str = "dev"
) -> pd.DataFrame:
    """One row per id scored in both runs: WER, both answers, both BERTScores, delta.

    Both preds files must have gone through evaluate() (needs *.scores.jsonl).
    """
    import pandas as pd

    def scored(preds_file: str | Path) -> tuple[dict, dict]:
        preds_file = Path(preds_file)
        answers = {r["id"]: r["answer"] for r in load_jsonl(preds_file)}
        f1 = {r["id"]: r["f1"] for r in load_jsonl(preds_file.with_suffix(".scores.jsonl"))}
        return answers, f1

    speech_answers, speech_f1 = scored(speech_preds)
    text_answers, text_f1 = scored(text_preds)
    asr = {r["id"]: r for r in load_jsonl(asr_file)}
    gold = {r["id"]: r for r in load_split("qa", split)}

    ids = sorted(set(speech_f1) & set(text_f1) & set(asr) & set(gold))
    df = pd.DataFrame(
        [
            {
                "id": i,
                "category": gold[i].get("category"),
                "country": gold[i].get("country"),
                "question": gold[i]["question"],
                "transcript": asr[i]["transcript"],
                "wer": _row_wer(asr[i], gold[i]["question"]),
                "answer": gold[i]["answer"],
                "pred_text": text_answers[i],
                "pred_speech": speech_answers[i],
                "f1_text": text_f1[i],
                "f1_speech": speech_f1[i],
            }
            for i in ids
        ]
    )
    if len(df):
        df["delta"] = df["f1_speech"] - df["f1_text"]
        df["wer_bin"] = df["wer"].map(wer_bin)
    return df


def wer_bin_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean BERTScore F1 for text vs speech per WER bin (df from join_t1_t2)."""
    order = [b[2] for b in WER_BINS]
    table = (
        df.groupby("wer_bin")
        .agg(n=("id", "size"), f1_text=("f1_text", "mean"), f1_speech=("f1_speech", "mean"), delta=("delta", "mean"))
        .reindex([b for b in order if b in set(df["wer_bin"])])
    )
    table["share"] = table["n"] / table["n"].sum()
    return table.round(4)


_CAP = re.compile(r"\b[A-Z][a-zA-Z'\-]*[a-zA-Z]")


def missed_names(ref: str, hyp: str) -> list[str]:
    """Capitalized words of the reference (except the first word) missing from the transcript."""
    hyp_words = set(normalize(hyp).split())
    missed = []
    for match in _CAP.finditer(ref or ""):
        if match.start() == 0:
            continue
        name = normalize(match.group())
        if name and any(word not in hyp_words for word in name.split()):
            missed.append(match.group())
    return missed
