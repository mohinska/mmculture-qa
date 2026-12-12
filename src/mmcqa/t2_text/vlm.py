"""VLM loading and answering, shared by scripts/run_vlm.py (Task 2) and scripts/run_cascade.py (Task 1 cascade).

One place for the model, prompt and generation code, so the cascade and Task 2 stay comparable.
Heavy imports (torch, transformers) are inside the functions: importing this file needs neither.
"""

from __future__ import annotations

import argparse

from mmcqa.t2_text.prompts import build_prompt

DTYPES = ("float16", "bfloat16", "float32")
MAX_NEW_TOKENS = 96  # covers the 45-word cap of gold_style_v1


def add_model_args(ap: argparse.ArgumentParser) -> None:
    """Arguments every VLM script takes: model, split, subset size, dtype, 4-bit."""
    ap.add_argument("--model", required=True, help="HF id, e.g. Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=200, help="subset size (seed 0); 0 = full split")
    ap.add_argument("--dtype", default="float16", choices=DTYPES)
    ap.add_argument("--load-4bit", action="store_true", help="bitsandbytes NF4, compute dtype = --dtype")


def run_settings(args: argparse.Namespace, task: str, max_new_tokens: int, **extra) -> dict:
    """Everything that changes the answers of a run, for save_run_meta(). extra: e.g. asr="whisper-large-v3-turbo"."""
    return {
        "task": task,
        **extra,
        "model_id": args.model,
        "prompt_id": args.prompt_id,
        "max_new_tokens": max_new_tokens,
        "dtype": args.dtype,
        "load_4bit": args.load_4bit,
        "do_sample": False,
        "seed": 0,
    }


def quant_config(dtype: str, load_4bit: bool):
    """BitsAndBytesConfig for NF4, or None."""
    if not load_4bit:
        return None
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=getattr(torch, dtype),
        bnb_4bit_use_double_quant=True,
    )


def load_vlm(
    model_id: str, dtype: str = "float16", load_4bit: bool = False, adapter: str | None = None, device_map: str = "auto"
) -> tuple:
    """(processor, model) for an image-text-to-text model from the HF Hub, optionally with a LoRA adapter.

    adapter: folder written by scripts/train_lora.py. Its processor is used, so images get the same size cap as in
    training. The adapter is merged into the weights (faster generation) unless the base model is 4-bit.
    device_map: "auto" (GPUs, then CPU) or one device such as "mps" (the viewer chat on a Mac).
    """
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(adapter or model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=getattr(torch, dtype),
        device_map=device_map,
        quantization_config=quant_config(dtype, load_4bit),
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        if not load_4bit:
            model = model.merge_and_unload()
    return processor, model


def chat_messages(image, text: str, answer: str | None = None) -> list[dict]:
    """One user turn (image + text) for apply_chat_template; with `answer`, also the assistant turn (training)."""
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]
    if answer is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return messages


def answer_vlm(
    processor, model, image_path: str, question: str, prompt_id: str, max_new_tokens: int, image_id: str | None = None
) -> str:
    """Greedy answer to one question about one image. image_id: dataset `id`, needed by retrieval prompts (rag_*)."""
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    return answer_image(processor, model, image, build_prompt(question, prompt_id, image_id), max_new_tokens)


def answer_image(processor, model, image, prompt: str, max_new_tokens: int) -> str:
    """Greedy answer to a ready prompt about a PIL image (an uploaded one too: the viewer chat)."""
    import torch

    messages = chat_messages(image, prompt)
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(gen[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0].strip()
