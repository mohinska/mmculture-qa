"""Task 1 cascade: ASR transcript + image -> the T2_Text VLM -> preds (no scoring here).

Same model loading, prompt and generation as Task 2 (t2_text/vlm.py);
only the question comes from asr/ instead of the text file.

Kaggle:  python t1_speech/run_cascade.py --model Qwen/Qwen3-VL-4B-Instruct --n 200
Needs asr/{split}_en_{asr}.jsonl (python t1_speech/run_asr.py --split dev).
Resumable: ids already in the preds file are skipped.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "shared"), str(ROOT / "t2_text")]

from tqdm import tqdm

from data import asr_path, load_jsonl, preds_path, require_media, save_jsonl, save_run_meta
from prompts import PROMPTS
from speech import ASR_SHORT, DEFAULT_ASR, cascade_inputs
from vlm import MAX_NEW_TOKENS, add_model_args, answer_vlm, load_vlm, run_settings

ap = argparse.ArgumentParser()
add_model_args(ap)
ap.add_argument("--prompt-id", default="gold_style_v1", choices=[p for p in PROMPTS if p != "official"])
ap.add_argument("--asr", default=DEFAULT_ASR, help="ASR run name, as in asr/{split}_en_{asr}.jsonl")
ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
args = ap.parse_args()

if "Omni" in args.model:
    sys.exit("Qwen2.5-Omni takes the audio itself: that is the end-to-end run, not the cascade")
asr_file = asr_path(args.split, args.asr)
if not asr_file.exists():
    sys.exit(f"{asr_file} not found. Run: python t1_speech/run_asr.py --split {args.split}")

name = f"{ASR_SHORT.get(args.asr, args.asr)}+{args.model.split('/')[-1]}"
out = preds_path("t1_speech_cascade", args.split, name, args.prompt_id)
done = {r["id"] for r in load_jsonl(out)} if out.exists() else set()
rows = [r for r in cascade_inputs(asr_file, args.split, n=args.n or None) if r["id"] not in done]
require_media(rows)
save_run_meta(out, run_settings(args, "t1_speech_cascade", args.max_new_tokens, asr=args.asr), n_done=len(done))
print(f"{len(done)} done, {len(rows)} to run -> {out}")

processor, model = load_vlm(args.model, args.dtype, args.load_4bit)
for row in tqdm(rows):
    pred = answer_vlm(processor, model, row["image_path"], row["question"], args.prompt_id, args.max_new_tokens)
    save_jsonl([{"id": row["id"], "answer": pred, "lang": row["lang"]}], out, append=True)

print(f"done: {out}. Score it with evaluate() (t1_speech/notebooks/11_cascade.ipynb).")
