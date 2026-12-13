"""Chat tab of the viewer (app/streamlit_app.py): one image + question at a time, base VLM or a LoRA adapter.

Prompts, image size cap (the adapter's processor) and greedy decoding are the ones of scripts/run_vlm.py, so a chat
answer is the answer an eval run would give. Each question is answered on its own, without the earlier turns, like
in the eval. Heavy imports (torch, transformers, peft) are inside the functions: importing this file needs neither.
"""

from __future__ import annotations

import json

from mmcqa.common.data import MODELS_DIR, adapter_path
from mmcqa.t2_text.prompts import PROMPTS, uses_retrieval

BASE_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_PROMPT = "gold_style_v1"
# the prompts of the selected systems; the others were rejected in results/experiments.md
CHAT_PROMPTS = ("gold_style_v1", "rag_v1", "fewshot_length_v1")
# float16 as in the Kaggle eval runs; on CPU float16 is slow or unsupported, so float32 there (about 17 GB for 4B)
DEVICE_DTYPES = {"cuda": "float16", "mps": "float16", "cpu": "float32"}


def pick_device() -> str:
    """cuda, mps (Apple Silicon) or cpu: the first one this machine has."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def local_adapters() -> list[str]:
    """Names of the adapters in models/ (folders with adapter_config.json), sorted."""
    if not MODELS_DIR.is_dir():
        return []
    return sorted(p.name for p in MODELS_DIR.iterdir() if (p / "adapter_config.json").is_file())


def train_settings(name: str) -> dict:
    """Training settings of an adapter (models/<name>/train_meta.json), or {} for an adapter without them."""
    path = adapter_path(name) / "train_meta.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("settings", {})


def chat_prompts(with_retrieval: bool) -> list[str]:
    """Prompt ids the chat offers. Retrieval prompts need a dataset image id (a dev example, not an upload).

    Only CHAT_PROMPTS: the plain adapter and the retrieval adapter prompts, and the best prompt without an adapter."""
    return [p for p in CHAT_PROMPTS if p in PROMPTS and (with_retrieval or not uses_retrieval(p))]


def default_prompt(adapter: str | None, prompts: list[str]) -> str:
    """The prompt an adapter was trained with (if offered), else gold_style_v1."""
    trained = train_settings(adapter).get("prompt_id") if adapter else None
    return trained if trained in prompts else DEFAULT_PROMPT


def load_chat_model(adapter: str | None, device: str) -> tuple:
    """(processor, model): the base VLM, with models/<adapter>/ merged in when given, on one device."""
    from mmcqa.t2_text.vlm import load_vlm

    base = train_settings(adapter).get("model", BASE_MODEL) if adapter else BASE_MODEL
    adapter_dir = str(adapter_path(adapter)) if adapter else None
    return load_vlm(base, DEVICE_DTYPES[device], adapter=adapter_dir, device_map=device)
