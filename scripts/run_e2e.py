"""Task 1 end-to-end (image + spoken question): Qwen2.5-Omni hears the audio itself, no ASR; writes preds (no scoring).

Colab / Kaggle:  python scripts/run_e2e.py --model Qwen/Qwen2.5-Omni-3B --load-4bit --n 200
Prompts: E2E_PROMPTS in src/mmcqa/t1_speech/speech.py (e2e_gold_style_v1 = gold_style_v1 without the text question).
Resumable: ids already in the preds file are skipped. --dry-run checks data and the preds name without a model (a Mac).
"""

import argparse
import sys

from tqdm import tqdm

from mmcqa.common.data import (
    check_ids,
    load_jsonl,
    load_split,
    meta_path,
    preds_path,
    require_media,
    save_jsonl,
    save_run_meta,
)
from mmcqa.t1_speech.speech import E2E_PROMPTS
from mmcqa.t2_text.vlm import (
    MAX_NEW_TOKENS,
    OMNI_MAX_NEW_TOKENS,
    add_model_args,
    answer_omni,
    load_omni,
    omni_messages,
    run_settings,
)

ap = argparse.ArgumentParser()
add_model_args(ap)
ap.add_argument("--prompt-id", default="e2e_gold_style_v1", choices=list(E2E_PROMPTS))
ap.add_argument(
    "--max-new-tokens", type=int, default=None, help=f"default {MAX_NEW_TOKENS}, {OMNI_MAX_NEW_TOKENS} for e2e_official"
)
ap.add_argument("--dry-run", action="store_true", help="check the data and the preds name, load no model")
args = ap.parse_args()

if "Omni" not in args.model:
    sys.exit("end-to-end needs a model that takes audio: Qwen/Qwen2.5-Omni-3B or Qwen/Qwen2.5-Omni-7B")
max_new = args.max_new_tokens or (OMNI_MAX_NEW_TOKENS if args.prompt_id == "e2e_official" else MAX_NEW_TOKENS)

out = preds_path("t1_speech_e2e", args.split, args.model.split("/")[-1], args.prompt_id)
done = {r["id"] for r in load_jsonl(out)} if out.exists() else set()
if done and not meta_path(out).exists():
    sys.exit(f"{out.name}: {len(done)} rows from another script (no .meta.json); use another --prompt-id")
rows = load_split("sqa", args.split, n=args.n or None)
duplicates = check_ids(rows)["duplicates"]
if duplicates:
    sys.exit(f"sqa {args.split}: {duplicates} duplicate ids, but preds are keyed by id")
rows = [r for r in rows if r["id"] not in done]
require_media(rows)
print(f"{len(done)} done, {len(rows)} to run -> {out}")
if args.dry_run:
    sys.exit(0)
save_run_meta(out, run_settings(args, "t1_speech_e2e", max_new, input="image+audio"), n_done=len(done))

processor, model = load_omni(args.model, args.dtype, args.load_4bit, args.device)
instruction = E2E_PROMPTS[args.prompt_id]
for row in tqdm(rows):
    messages = omni_messages(row["image_path"], instruction, audio_path=row["audio_path"])
    pred = answer_omni(processor, model, messages, max_new)
    save_jsonl([{"id": row["id"], "answer": pred, "lang": row["lang"]}], out, append=True)

print(f"done: {out}. Score it with evaluate() (notebooks/15_e2e.ipynb).")
