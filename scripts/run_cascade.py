"""Task 1 cascade: ASR transcript + image -> the T2_Text VLM -> preds (no scoring here).

Same model loading, prompt and generation as Task 2 (mmcqa.t2_text.vlm);
only the question comes from asr/ instead of the text file.

Kaggle:  python scripts/run_cascade.py --model Qwen/Qwen3-VL-4B-Instruct --n 200
Needs asr/{split}_en_{asr}.jsonl with every id of the subset (python scripts/run_asr.py --split dev, same --n).
Resumable: ids already in the preds file are skipped.
All 1000 dev ids, next to the n=200 run of the same config (--tag keeps its files untouched):
         python scripts/run_cascade.py --model Qwen/Qwen3-VL-4B-Instruct --n 0 --tag n1000
"""

import argparse
import re
import sys

from tqdm import tqdm

from mmcqa.common.data import asr_path, load_jsonl, preds_path, require_media, save_jsonl, save_run_meta
from mmcqa.t1_speech.speech import ASR_SHORT, DEFAULT_ASR, cascade_inputs
from mmcqa.t2_text.prompts import PROMPTS
from mmcqa.t2_text.vlm import MAX_NEW_TOKENS, add_model_args, answer_vlm, load_vlm, run_settings

ap = argparse.ArgumentParser()
add_model_args(ap)
ap.add_argument("--prompt-id", default="gold_style_v1", choices=[p for p in PROMPTS if p != "official"])
ap.add_argument("--asr", default=DEFAULT_ASR, help="ASR run name, as in asr/{split}_en_{asr}.jsonl")
ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
ap.add_argument("--tag", help="suffix of the model part of the preds name, e.g. n1000 (letters, digits, -)")
args = ap.parse_args()

if "Omni" in args.model:
    sys.exit("Qwen2.5-Omni takes the audio itself: that is the end-to-end run, not the cascade")
if args.tag and not re.fullmatch(r"[A-Za-z0-9-]+", args.tag):
    sys.exit(f"--tag {args.tag!r}: use only letters, digits and - (it becomes part of the preds name)")
asr_file = asr_path(args.split, args.asr)
if not asr_file.exists():
    sys.exit(f"{asr_file} not found. Run: python scripts/run_asr.py --split {args.split} --n {args.n}")

model_short = f"{ASR_SHORT.get(args.asr, args.asr)}+{args.model.split('/')[-1]}" + (f"-{args.tag}" if args.tag else "")
out = preds_path("t1_speech_cascade", args.split, model_short, args.prompt_id)
done = {r["id"] for r in load_jsonl(out)} if out.exists() else set()
rows = [r for r in cascade_inputs(asr_file, args.split, n=args.n or None) if r["id"] not in done]
require_media(rows)
settings = run_settings(args, "t1_speech_cascade", args.max_new_tokens, asr=args.asr, tag=args.tag)
save_run_meta(out, settings, n_done=len(done))
print(f"{len(done)} done, {len(rows)} to run -> {out}")

processor, model = load_vlm(args.model, args.dtype, args.load_4bit, device_map=args.device)
for row in tqdm(rows):
    pred = answer_vlm(processor, model, row["image_path"], row["question"], args.prompt_id, args.max_new_tokens)
    save_jsonl([{"id": row["id"], "answer": pred, "lang": row["lang"]}], out, append=True)

print(f"done: {out}. Score it with evaluate() (notebooks/11_cascade.ipynb).")
