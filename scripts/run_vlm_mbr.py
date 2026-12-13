"""Task 2 (image + text question): k sampled answers per question, the MBR one goes to the preds file.

Kaggle / Colab:  python scripts/run_vlm_mbr.py --model Qwen/Qwen3-VL-4B-Instruct --adapter lora_r16_n10000 --n 200
The preds name gets `-mbr<k>` after the model (and adapter), so no earlier run is overwritten:
  preds/t2_text_dev_en_Qwen3-VL-4B-Instruct-lora_r16_n10000-mbr8_gold_style_v1.jsonl
Next to it: `<preds name>.candidates.jsonl`, all candidates of every id (the greedy answer first), for analysis.
When the split has gold answers the script also prints greedy / MBR / oracle best-of-k F1 (the gold answer is only
used for this printout, never to choose): the oracle is the ceiling that any choice among the candidates could reach.
Resumable: ids already in the preds file are skipped. Needs no gold answers, so --split devtest works.
"""

import argparse
import statistics
import sys
import zlib
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from mmcqa.common.data import (
    adapter_path,
    load_jsonl,
    load_split,
    preds_path,
    require_media,
    save_jsonl,
    save_run_meta,
)
from mmcqa.common.metrics import f1_one
from mmcqa.t2_text.mbr import pick_mbr
from mmcqa.t2_text.prompts import PROMPTS, build_prompt, uses_knowledge, uses_retrieval
from mmcqa.t2_text.vlm import MAX_NEW_TOKENS, add_model_args, answer_image, load_vlm, run_settings, sample_answers

ap = argparse.ArgumentParser()
add_model_args(ap)
ap.add_argument("--prompt-id", default="gold_style_v1", choices=[p for p in PROMPTS if p != "official"])
ap.add_argument("--adapter", help="name of a LoRA adapter in models/ (scripts/train_lora.py)")
ap.add_argument("--k", type=int, default=8, help="sampled answers per question (the greedy answer is added)")
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--top-p", type=float, default=0.9)
ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
args = ap.parse_args()
if uses_retrieval(args.prompt_id) or uses_knowledge(args.prompt_id):
    sys.exit("MBR is meant for the plain prompts; rag_* prompts need the index, run them with scripts/run_vlm.py")
if "Omni" in args.model:
    sys.exit("MBR is for image-text-to-text models, not Qwen2.5-Omni")

short = args.model.split("/")[-1] + (f"-{args.adapter}" if args.adapter else "") + f"-mbr{args.k}"
adapter_dir = str(adapter_path(args.adapter)) if args.adapter else None
if adapter_dir and not Path(adapter_dir, "adapter_config.json").exists():
    sys.exit(f"{adapter_dir}: no adapter there. Train it with scripts/train_lora.py --name {args.adapter}")
out = preds_path("t2_text", args.split, short, args.prompt_id)
candidates_file = out.with_suffix(".candidates.jsonl")
done = {r["id"] for r in load_jsonl(out)} if out.exists() else set()
all_rows = load_split("qa", args.split, n=args.n or None)
rows = [r for r in all_rows if r["id"] not in done]
require_media(rows)
settings = run_settings(args, "t2_text", args.max_new_tokens, adapter=args.adapter) | {
    "do_sample": True,
    "mbr": {"k": args.k, "temperature": args.temperature, "top_p": args.top_p, "greedy_included": True},
}
save_run_meta(out, settings, n_done=len(done))
print(f"{len(done)} done, {len(rows)} to run -> {out}")

processor, model = load_vlm(args.model, args.dtype, args.load_4bit, adapter_dir, args.device)

# ponytail: one row per call (the k samples are one generate call); batch rows if a full devtest run is too slow.
for row in tqdm(rows):
    torch.manual_seed(zlib.crc32(row["id"].encode()))  # a resumed run draws the same samples
    image = Image.open(row["image_path"]).convert("RGB")
    prompt = build_prompt(row["question"], args.prompt_id, row["id"])
    greedy = answer_image(processor, model, image, prompt, args.max_new_tokens)
    samples = sample_answers(processor, model, image, prompt, args.max_new_tokens, args.k, args.temperature, args.top_p)
    candidates = [greedy, *samples]
    save_jsonl([{"id": row["id"], "candidates": candidates}], candidates_file, append=True)
    save_jsonl([{"id": row["id"], "answer": pick_mbr(candidates), "lang": row["lang"]}], out, append=True)

print(f"done: {out}. Score it locally with evaluate() (make reproduce PREDS={out}).")

if all("answer" in r for r in all_rows):  # dev: how much room is there above greedy and the MBR choice?
    gold = {r["id"]: r["answer"] for r in all_rows}
    candidates_of = {r["id"]: r["candidates"] for r in load_jsonl(candidates_file)}
    chosen = {r["id"]: r["answer"] for r in load_jsonl(out)}
    ids = [i for i in gold if i in candidates_of and i in chosen]
    greedy_f1 = statistics.mean(f1_one(candidates_of[i][0], gold[i]) for i in ids)
    mbr_f1 = statistics.mean(f1_one(chosen[i], gold[i]) for i in ids)
    oracle_f1 = statistics.mean(max(f1_one(c, gold[i]) for c in candidates_of[i]) for i in ids)
    print(f"n={len(ids)}  greedy {greedy_f1:.4f}  MBR {mbr_f1:.4f}  oracle best-of-{args.k + 1} {oracle_f1:.4f}")
