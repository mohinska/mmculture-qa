"""VLM loading and answering, shared by scripts/run_vlm.py (Task 2), scripts/run_cascade.py (Task 1 cascade) and
scripts/run_e2e.py (Task 1 end-to-end, Qwen2.5-Omni with the audio question).

One place for the model, prompt and generation code, so the cascade, end-to-end and Task 2 stay comparable.
Heavy imports (torch, transformers) are inside the functions: importing this file needs neither.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mmcqa.t2_text.prompts import build_prompt

DTYPES = ("float16", "bfloat16", "float32")
MAX_NEW_TOKENS = 96  # covers the 45-word cap of gold_style_v1
# image processor config, one of these names depending on the transformers version that saved it
PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json")
# Qwen2.5-Omni expects its own system identity (copied from the official baseline).
OMNI_SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
    "perceiving auditory and visual inputs, as well as generating text and speech."
)
OMNI_MAX_NEW_TOKENS = 64  # as in the official baseline
OMNI_MAX_PIXELS = 512 * 28 * 28


def add_model_args(ap: argparse.ArgumentParser) -> None:
    """Arguments every VLM script takes: model, split, subset size, dtype, 4-bit."""
    ap.add_argument("--model", required=True, help="HF id, e.g. Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=200, help="subset size (seed 0); 0 = full split")
    ap.add_argument("--dtype", default="float16", choices=DTYPES)
    ap.add_argument("--load-4bit", action="store_true", help="bitsandbytes NF4, compute dtype = --dtype")
    ap.add_argument("--device", default="auto", help='"auto" (GPUs, then CPU: Kaggle, Colab) or one: mps, cuda, cpu')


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
    from transformers import AutoModelForImageTextToText

    processor = load_processor(model_id, adapter)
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


def load_omni(model_id: str, dtype: str = "float16", load_4bit: bool = False, device_map: str = "auto") -> tuple:
    """(processor, model) for Qwen2.5-Omni: only the thinker, the text-producing half (no speech decoder)."""
    import torch
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    processor = Qwen2_5OmniProcessor.from_pretrained(model_id, max_pixels=OMNI_MAX_PIXELS)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=getattr(torch, dtype),
        device_map=device_map,
        quantization_config=quant_config(dtype, load_4bit),
        attn_implementation="sdpa",
    )
    model.eval()
    return processor, model


def omni_messages(
    image_path: str, instruction: str, question: str | None = None, audio_path: str | None = None
) -> list[dict]:
    """The Omni system turn and one user turn: the image, the question as text or as audio, then the instruction."""
    if (question is None) == (audio_path is None):
        raise ValueError("pass exactly one of question (text, Task 2) and audio_path (spoken, Task 1 end-to-end)")
    asked = {"type": "text", "text": question} if audio_path is None else {"type": "audio", "audio": audio_path}
    return [
        {"role": "system", "content": [{"type": "text", "text": OMNI_SYSTEM}]},
        {
            "role": "user",
            "content": [{"type": "image", "image": image_path}, asked, {"type": "text", "text": instruction}],
        },
    ]


def answer_omni(processor, model, messages: list[dict], max_new_tokens: int) -> str:
    """Greedy answer of Qwen2.5-Omni to omni_messages()."""
    import torch
    from qwen_omni_utils import process_mm_info

    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False,
    )
    inputs = inputs.to(model.device).to(model.dtype)
    with torch.inference_mode():
        gen = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
    answer = processor.batch_decode(
        gen[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()
    del inputs, gen
    torch.cuda.empty_cache()  # avoids a slow creep to OOM over a long run
    return answer


def has_processor(adapter: str | Path) -> bool:
    """True if an adapter folder has its own image processor (train_lora.py saves it; trainer checkpoints do not)."""
    return any((Path(adapter) / name).is_file() for name in PROCESSOR_FILES)


def adapter_image_cap(adapter: str | Path) -> int:
    """Image size cap (visual tokens) of an adapter: from its train_meta.json, else the training default."""
    from mmcqa.t2_text.lora import MAX_IMAGE_TOKENS  # lazy: lora.py imports this file

    meta = Path(adapter) / "train_meta.json"
    if not meta.is_file():
        return MAX_IMAGE_TOKENS
    return json.loads(meta.read_text(encoding="utf-8"))["settings"].get("max_image_tokens", MAX_IMAGE_TOKENS)


def load_processor(model_id: str, adapter: str | None = None):
    """The adapter's processor if it has one, else the base model's, capped at the adapter's training image size.

    The fallback is for a trainer checkpoint (checkpoints/checkpoint-N/) used as the adapter: it has the tokenizer but
    no image processor, and without the cap images would get ~1,200 visual tokens instead of the trained 512."""
    from transformers import AutoProcessor

    if adapter is None:
        return AutoProcessor.from_pretrained(model_id)
    if has_processor(adapter):
        return AutoProcessor.from_pretrained(adapter)
    from mmcqa.t2_text.lora import limit_image_tokens

    cap = adapter_image_cap(adapter)
    print(f"warning: {adapter} has no image processor; using the one of {model_id}, capped at {cap} image tokens")
    processor = AutoProcessor.from_pretrained(model_id)
    limit_image_tokens(processor, cap)
    return processor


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
    return generate_answers(processor, model, image, prompt, max_new_tokens, do_sample=False)[0]


def sample_answers(
    processor, model, image, prompt: str, max_new_tokens: int, k: int, temperature: float = 0.7, top_p: float = 0.9
) -> list[str]:
    """k sampled answers to a ready prompt about a PIL image (the candidates of scripts/run_vlm_mbr.py)."""
    return generate_answers(
        processor,
        model,
        image,
        prompt,
        max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        num_return_sequences=k,
    )


def prompt_inputs(processor, model, image, prompt: str):
    """Model inputs (token ids, image tensors) of one user turn plus the generation prompt, on the model's device."""
    messages = chat_messages(image, prompt)
    return processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)


def generate_answers(processor, model, image, prompt: str, max_new_tokens: int, **generation) -> list[str]:
    """The decoded answers of one generate() call; `generation` goes to generate() (do_sample, num_return_sequences)."""
    import torch

    inputs = prompt_inputs(processor, model, image, prompt)
    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, **generation)
    answers = processor.batch_decode(gen[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return [answer.strip() for answer in answers]
