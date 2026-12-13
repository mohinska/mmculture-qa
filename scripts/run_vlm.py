"""Task 2 (image + text question): run a VLM on a split and write preds (no scoring here).

Kaggle:  python scripts/run_vlm.py --model Qwen/Qwen3-VL-4B-Instruct --n 5
Qwen2.5-Omni (official baseline layout, prompt id forced to `official`):
               python scripts/run_vlm.py --model Qwen/Qwen2.5-Omni-3B --n 0 --load-4bit
Fine-tuned (LoRA adapter from scripts/train_lora.py; preds name gets the adapter name):
               python scripts/run_vlm.py --model Qwen/Qwen3-VL-4B-Instruct --adapter lora_r16 --n 200
Retrieval prompts (rag_v1, rag_length_v1) need the image index: python scripts/build_image_index.py --splits train dev
Resumable: ids already in the preds file are skipped. Needs no gold answers, so --split devtest works.
"""

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

from mmcqa.common.data import adapter_path, load_jsonl, load_split, preds_path, require_media, save_jsonl, save_run_meta
from mmcqa.t2_text import knowledge, rag
from mmcqa.t2_text.prompts import OFFICIAL, PROMPTS, uses_knowledge, uses_retrieval
from mmcqa.t2_text.vlm import MAX_NEW_TOKENS, add_model_args, answer_vlm, load_vlm, quant_config, run_settings

# Qwen2.5-Omni expects its own system identity (copied from the official baseline).
OMNI_SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
    "perceiving auditory and visual inputs, as well as generating text and speech."
)
OMNI_MAX_NEW_TOKENS = 64  # as in the official baseline

ap = argparse.ArgumentParser()
add_model_args(ap)
ap.add_argument("--prompt-id", default="gold_style_v1", choices=list(PROMPTS))
ap.add_argument(
    "--max-new-tokens", type=int, default=None, help=f"default {MAX_NEW_TOKENS} ({OMNI_MAX_NEW_TOKENS} for Omni)"
)
ap.add_argument("--adapter", help="name of a LoRA adapter in models/ (scripts/train_lora.py)")
args = ap.parse_args()

omni = "Omni" in args.model
if omni and args.prompt_id != "official":
    print(f"warning: Omni uses the official prompt layout, ignoring --prompt-id {args.prompt_id}")
    args.prompt_id = "official"
if not omni and args.prompt_id == "official":
    sys.exit("prompt id `official` is only for Qwen2.5-Omni; use plain or gold_style_v1")
if omni and args.adapter:
    sys.exit("--adapter is only for image-text-to-text models, not Qwen2.5-Omni")
max_new = args.max_new_tokens or (OMNI_MAX_NEW_TOKENS if omni else MAX_NEW_TOKENS)

short = args.model.split("/")[-1] + (f"-{args.adapter}" if args.adapter else "")
adapter_dir = str(adapter_path(args.adapter)) if args.adapter else None
if adapter_dir and not Path(adapter_dir, "adapter_config.json").exists():
    sys.exit(f"{adapter_dir}: no adapter there. Train it with scripts/train_lora.py --name {args.adapter}")
out = preds_path("t2_text", args.split, short, args.prompt_id)
done = {r["id"] for r in load_jsonl(out)} if out.exists() else set()
rows = [r for r in load_split("qa", args.split, n=args.n or None) if r["id"] not in done]
require_media(rows)
extra = {"adapter": args.adapter} | ({"retrieval": rag.settings()} if uses_retrieval(args.prompt_id) else {})
if uses_knowledge(args.prompt_id):  # rag_wiki_v1 also needs index/wiki_kb.jsonl: scripts/build_wiki_kb.py
    extra["background"] = knowledge.settings()
save_run_meta(out, run_settings(args, "t2_text", max_new, **extra), n_done=len(done))
print(f"{len(done)} done, {len(rows)} to run -> {out}")

# ponytail: one row per generate call, batch if the full dev run is too slow.
if omni:
    # lazy: only the Omni path needs these (transformers>=4.52, qwen-omni-utils)
    import torch
    from qwen_omni_utils import process_mm_info
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model, max_pixels=512 * 28 * 28)
    # the thinker is the text-producing half; loading it alone skips the speech decoder
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=getattr(torch, args.dtype),
        device_map="auto",
        quantization_config=quant_config(args.dtype, args.load_4bit),
        attn_implementation="sdpa",
    )
    model.eval()
else:
    processor, model = load_vlm(args.model, args.dtype, args.load_4bit, adapter_dir, args.device)


def answer_omni(row):
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": OMNI_SYSTEM}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": row["image_path"]},
                {"type": "text", "text": row["question"]},
                {"type": "text", "text": OFFICIAL},
            ],
        },
    ]
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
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
        gen = model.generate(**inputs, do_sample=False, max_new_tokens=max_new)
    text_out = processor.batch_decode(
        gen[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()
    del inputs, gen
    torch.cuda.empty_cache()  # avoids a slow creep to OOM over a long run
    return text_out


for row in tqdm(rows):
    try:
        pred = (
            answer_omni(row)
            if omni
            else answer_vlm(processor, model, row["image_path"], row["question"], args.prompt_id, max_new, row["id"])
        )
    except Exception as exc:  # Omni only: one bad item must not stop the run (official script)
        if not omni:
            raise
        print(f"  [{row['id'][:12]}] failed: {type(exc).__name__}: {str(exc)[:120]}")
        pred = ""
    save_jsonl([{"id": row["id"], "answer": pred, "lang": row["lang"]}], out, append=True)

print(f"done: {out}. Score it locally with evaluate() (notebooks/20_baselines.ipynb).")
