"""Task 2: LoRA fine-tuning of a VLM on the train split (image + question -> gold answer). Kaggle GPU only.

Smoke test:  python scripts/train_lora.py --name lora_smoke --n 32 --max-steps 4
Full run:    python scripts/train_lora.py --name lora_r16 --n 0
Continue an adapter on chosen answers (rejection sampling): --init-adapter <name> --targets <targets.jsonl>
Writes the adapter and its processor to models/<name>/ (MMCQA_OUT/models on Kaggle), settings to
models/<name>.meta.json. Resumable: the same command continues from the last checkpoint in models/<name>/checkpoints/.
Then answer dev with it: python scripts/run_vlm.py --model Qwen/Qwen3-VL-4B-Instruct --adapter lora_r16 --n 200
The training loss every 5 steps goes to models/<name>/train_log.json, uploaded with the adapter (scripts/hub_sync.py).
"""

import argparse
import json
import shutil

import torch
from transformers import Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from mmcqa.common.data import adapter_path, load_jsonl, load_split, meta_path, require_media, save_run_meta
from mmcqa.t2_text import rag
from mmcqa.t2_text.lora import (
    MAX_IMAGE_TOKENS,
    TRAIN_PROMPTS,
    AnswerCollator,
    add_lora,
    limit_image_tokens,
    load_adapter_trainable,
)
from mmcqa.t2_text.prompts import uses_retrieval
from mmcqa.t2_text.selftrain import replace_answers
from mmcqa.t2_text.vlm import DTYPES, load_vlm

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True, help="adapter name: models/<name>/ and part of the preds file name")
ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
ap.add_argument("--n", type=int, default=200, help="train subset size (seed --seed); 0 = all 10,000 rows")
ap.add_argument("--prompt-id", default="gold_style_v1", choices=TRAIN_PROMPTS, help="use the same id in run_vlm.py")
ap.add_argument("--dtype", default="float16", choices=DTYPES, help="T4 has no bfloat16: keep float16 on Kaggle")
ap.add_argument("--max-image-tokens", type=int, default=MAX_IMAGE_TOKENS, help="image size cap, saved with the adapter")
ap.add_argument(
    "--init-adapter", help="continue training this adapter of models/ instead of a new LoRA (rank etc. come from it)"
)
ap.add_argument(
    "--targets", help="jsonl of {id, answer}: train only on these rows, with these answers (rejection sampling)"
)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--dropout", type=float, default=0.05)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--max-steps", type=int, default=-1, help="> 0 overrides --epochs (smoke tests)")
ap.add_argument("--batch-size", type=int, default=1, help="per step; effective batch = batch-size x grad-accum")
ap.add_argument("--grad-accum", type=int, default=16)
ap.add_argument("--save-steps", type=int, default=100, help="checkpoint every N optimizer steps")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--push-to-hub", help="optional private HF repo id, e.g. <user>/mmcqa-lora_r16 (HF_TOKEN with write)")
args = ap.parse_args()

out = adapter_path(args.name)
rows = load_split("qa", "train", n=args.n or None, seed=args.seed)
if args.targets:
    rows = replace_answers(load_split("qa", "train"), load_jsonl(args.targets))
require_media(rows)
settings = {k: v for k, v in vars(args).items() if k != "push_to_hub"}
settings |= {"task": "t2_text", "split": "train", "n_rows": len(rows), "loss": "answer tokens only"}
if uses_retrieval(args.prompt_id):  # needs index/train_<model>.npz: scripts/build_image_index.py --splits train
    settings["retrieval"] = rag.settings()
    rag.rag_retriever()  # fails now, not inside the first batch, when the index is missing
save_run_meta(out, settings)  # a rerun with other settings under the same name stops here
print(f"{len(rows)} train rows -> {out}")

set_seed(args.seed)
processor, model = load_vlm(args.model, args.dtype)
limit_image_tokens(processor, args.max_image_tokens)
if args.init_adapter:
    model = load_adapter_trainable(model, str(adapter_path(args.init_adapter)))
else:
    model = add_lora(model, args.rank, args.alpha, args.dropout)
model.print_trainable_parameters()

checkpoints = out / "checkpoints"
training_args = TrainingArguments(
    output_dir=str(checkpoints),
    per_device_train_batch_size=args.batch_size,
    gradient_accumulation_steps=args.grad_accum,
    num_train_epochs=args.epochs,
    max_steps=args.max_steps,
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    fp16=args.dtype == "float16",
    bf16=args.dtype == "bfloat16",
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=5,
    save_steps=args.save_steps,
    save_total_limit=2,
    remove_unused_columns=False,  # the collator needs image_path, question and answer
    dataloader_num_workers=2,
    report_to="none",  # the loss log is saved to train_log.json below
    run_name=f"t2_text_{args.name}",
    seed=args.seed,
)
trainer = Trainer(
    model=model, args=training_args, train_dataset=rows, data_collator=AnswerCollator(processor, args.prompt_id)
)
resume = get_last_checkpoint(str(checkpoints)) if checkpoints.is_dir() else None
if resume:
    print(f"resuming from {resume}")
metrics = trainer.train(resume_from_checkpoint=resume).metrics
print(
    f"train loss {metrics['train_loss']:.4f}, {metrics['train_samples_per_second']:.2f} rows/s, "
    f"{metrics['train_runtime'] / 3600:.2f} h, peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"
)

model.save_pretrained(out)
processor.save_pretrained(out)  # with the image size cap, so run_vlm.py --adapter sees the same images
shutil.copy(meta_path(out), out / "train_meta.json")  # the adapter folder alone is enough to reproduce the run
# loss, learning rate and grad norm every 5 steps, the final train metrics, peak GPU memory: the training log
log = trainer.state.log_history + [{"peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}]
(out / "train_log.json").write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")
if args.push_to_hub:
    model.push_to_hub(args.push_to_hub, private=True)
    processor.push_to_hub(args.push_to_hub, private=True)
print(f"done: {out}. Next: scripts/run_vlm.py --adapter {args.name} --prompt-id {args.prompt_id}")
