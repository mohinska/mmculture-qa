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
from mmcqa.t2_text.vlm import (
    MAX_NEW_TOKENS,
    OMNI_MAX_NEW_TOKENS,
    add_model_args,
    answer_omni,
    answer_vlm,
    load_omni,
    load_vlm,
    omni_messages,
    run_settings,
)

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
if omni:  # the official baseline layout: image, text question, OFFICIAL instruction (mmcqa.t2_text.vlm)
    processor, model = load_omni(args.model, args.dtype, args.load_4bit, args.device)
else:
    processor, model = load_vlm(args.model, args.dtype, args.load_4bit, adapter_dir, args.device)


def answer_omni_row(row):
    return answer_omni(processor, model, omni_messages(row["image_path"], OFFICIAL, question=row["question"]), max_new)


for row in tqdm(rows):
    try:
        pred = (
            answer_omni_row(row)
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
