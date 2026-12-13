"""Task 2, rejection sampling: sample k answers per unseen train question, keep the one closest to the gold answer.

Kaggle / Colab:
  python scripts/run_rejection_sampling.py --adapter lora_rag_r16_n4000 --prompt-id rag_v1 --n 1000 --k 6
Rows are train questions the adapter was NOT trained on (selftrain.unseen_rows). Per row: the greedy answer plus k
samples; the candidate with the highest BERTScore F1 to the gold answer is the target, if that F1 reaches --threshold.
Writes next to each other (name: <model>-<adapter>-rs<k>, split train):
  preds/t2_text_train_en_<name>_<prompt>.candidates.jsonl   all candidates per id (resumable: ids done are skipped)
  preds/t2_text_train_en_<name>_<prompt>.targets.jsonl      {id, answer, f1} of the chosen ones, rewritten every run
Then train on them: python scripts/train_lora.py --init-adapter <adapter> --targets <the targets file> ...
"""

import argparse
import statistics
import zlib

import torch
from PIL import Image
from tqdm import tqdm

from mmcqa.common.data import (
    adapter_path,
    load_jsonl,
    preds_path,
    require_media,
    save_jsonl,
    save_run_meta,
)
from mmcqa.t2_text.prompts import PROMPTS, build_prompt, uses_knowledge
from mmcqa.t2_text.selftrain import best_samples, unseen_rows
from mmcqa.t2_text.vlm import MAX_NEW_TOKENS, answer_image, load_vlm, sample_answers

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
ap.add_argument("--adapter", required=True, help="name of the LoRA adapter in models/ that answers (and is improved)")
ap.add_argument("--prompt-id", default="rag_v1", choices=[p for p in PROMPTS if p != "official"])
ap.add_argument("--n", type=int, default=1000, help="unseen train rows to sample for (seed 0 order)")
ap.add_argument("--k", type=int, default=6, help="sampled answers per question (the greedy answer is added)")
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--threshold", type=float, default=0.88, help="keep a target only if its F1 to the gold reaches this")
ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
ap.add_argument("--device", default="auto", help='"auto" (GPUs, then CPU: Kaggle, Colab) or one: mps, cuda, cpu')
args = ap.parse_args()
if uses_knowledge(args.prompt_id):
    raise SystemExit("rag_wiki_v1 needs the Wikipedia index; use rag_v1")

adapter_dir = adapter_path(args.adapter)
if not (adapter_dir / "adapter_config.json").exists():
    raise SystemExit(f"{adapter_dir}: no adapter there (python scripts/hub_sync.py pull-adapter {args.adapter})")
short = f"{args.model.split('/')[-1]}-{args.adapter}-rs{args.k}"
base = preds_path("t2_text", "train", short, args.prompt_id)
candidates_file = base.with_suffix(".candidates.jsonl")
targets_file = base.with_suffix(".targets.jsonl")

all_rows = unseen_rows()[: args.n]
done = {r["id"] for r in load_jsonl(candidates_file)} if candidates_file.exists() else set()
rows = [r for r in all_rows if r["id"] not in done]
require_media(rows)
settings = {
    "task": "t2_text",
    "split": "train",
    "model_id": args.model,
    "adapter": args.adapter,
    "prompt_id": args.prompt_id,
    "rows": "train rows outside load_split(n=4000, seed=0), in file order",
    "n": args.n,
    "k": args.k,
    "temperature": args.temperature,
    "top_p": args.top_p,
    "threshold": args.threshold,
    "max_new_tokens": args.max_new_tokens,
    "dtype": args.dtype,
}
save_run_meta(base, settings, n_done=len(done))
print(f"{len(done)} done, {len(rows)} to run -> {candidates_file}")

if rows:
    processor, model = load_vlm(args.model, args.dtype, False, str(adapter_dir), args.device)
    for row in tqdm(rows, total=len(rows)):
        torch.manual_seed(zlib.crc32(row["id"].encode()))  # a resumed run draws the same samples
        image = Image.open(row["image_path"]).convert("RGB")
        prompt = build_prompt(row["question"], args.prompt_id, row["id"])
        greedy = answer_image(processor, model, image, prompt, args.max_new_tokens)
        samples = sample_answers(
            processor, model, image, prompt, args.max_new_tokens, args.k, args.temperature, args.top_p
        )
        save_jsonl([{"id": row["id"], "candidates": [greedy, *samples]}], candidates_file, append=True)

gold = {r["id"]: r["answer"] for r in all_rows}
candidates = {r["id"]: r["candidates"] for r in load_jsonl(candidates_file) if r["id"] in gold}
selected = best_samples(candidates, gold, args.threshold)
save_jsonl(selected, targets_file)
if not selected:
    raise SystemExit(f"no question has a candidate with F1 >= {args.threshold}: lower --threshold")
print(
    f"{len(selected)} of {len(candidates)} questions have a candidate with F1 >= {args.threshold}; "
    f"mean F1 of the chosen {statistics.mean(r['f1'] for r in selected):.4f}"
)
print(f"done: {targets_file}")
