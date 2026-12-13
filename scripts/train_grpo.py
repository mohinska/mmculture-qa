"""Task 2, GRPO: the adapter answers unseen train questions, BERTScore F1 to the gold answer is the reward.

Kaggle / Colab:
  python scripts/train_grpo.py --adapter lora_rag_r16_n4000 --name lora_rag_grpo_r16_n4000 --prompt-id rag_v1
Smoke test (a few minutes): add  --steps 2 --prompts-per-step 1 --group-size 2 --val-n 2 --val-every 1
Per step: --prompts-per-step questions, --group-size sampled answers each (temperature 1); the answers above their
group's average F1 are made more likely, those below it less likely (selftrain.group_advantages). The questions are
unseen train rows (selftrain.unseen_rows); --val-n of them are held out to pick the best checkpoint, so the dev split
stays untouched until the final scoring. The adapter in models/<name>/ is the best one on that held-out set.
Resumable: the same command continues from models/<name>/checkpoints/ (the optimizer state restarts).
Then answer dev: python scripts/run_vlm.py --model Qwen/Qwen3-VL-4B-Instruct --adapter <name> --prompt-id rag_v1 --n 200
"""

import argparse
import json
import shutil
import statistics
import time
import zlib

import torch
from PIL import Image
from tqdm import tqdm

from mmcqa.common.data import adapter_path, meta_path, require_media, save_run_meta
from mmcqa.common.metrics import f1_one
from mmcqa.t2_text import rag
from mmcqa.t2_text.grpo import disable_dropout, mean_logprob, sample_group
from mmcqa.t2_text.lora import TRAIN_PROMPTS, limit_image_tokens, load_adapter_trainable
from mmcqa.t2_text.prompts import build_prompt, uses_retrieval
from mmcqa.t2_text.selftrain import group_advantages, split_val, unseen_rows
from mmcqa.t2_text.vlm import DTYPES, MAX_NEW_TOKENS, adapter_image_cap, generate_answers, load_vlm

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
ap.add_argument("--adapter", required=True, help="adapter in models/ to start from")
ap.add_argument("--name", required=True, help="the improved adapter: models/<name>/")
ap.add_argument("--prompt-id", default="rag_v1", choices=TRAIN_PROMPTS, help="the prompt the adapter was trained with")
ap.add_argument("--steps", type=int, default=150, help="optimizer steps at most")
ap.add_argument("--max-hours", type=float, default=4.0, help="stop (and keep the best adapter) after this long")
ap.add_argument("--prompts-per-step", type=int, default=4)
ap.add_argument("--group-size", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--std-floor", type=float, default=0.02, help="smallest reward spread a group is divided by")
ap.add_argument("--val-n", type=int, default=150, help="held-out unseen train rows that pick the best checkpoint")
ap.add_argument("--val-every", type=int, default=40, help="steps between two validations")
ap.add_argument("--save-every", type=int, default=20, help="steps between two resume checkpoints")
ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
ap.add_argument("--dtype", default="float16", choices=DTYPES)
ap.add_argument("--device", default="auto", help='"auto" (GPUs, then CPU: Kaggle, Colab) or one: mps, cuda, cpu')
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

init_dir, out = adapter_path(args.adapter), adapter_path(args.name)
if not (init_dir / "adapter_config.json").exists():
    raise SystemExit(f"{init_dir}: no adapter there (python scripts/hub_sync.py pull-adapter {args.adapter})")
if uses_retrieval(args.prompt_id):
    rag.rag_retriever()  # fails now, not at the first question, when the index is missing

val_rows, pool = split_val(unseen_rows(), args.val_n, args.seed)
batches = [
    pool[i : i + args.prompts_per_step] for i in range(0, args.steps * args.prompts_per_step, args.prompts_per_step)
]
if len(pool) < args.steps * args.prompts_per_step:
    raise SystemExit(f"{len(pool)} unseen rows are not enough for {args.steps} steps: lower --steps")
require_media(val_rows + [row for batch in batches for row in batch])
settings = dict(vars(args)) | {"task": "t2_text", "reward": "BERTScore F1 to the gold answer"}
save_run_meta(out, settings)

checkpoints = out / "checkpoints"
state_file = checkpoints / "grpo_state.json"
state = json.loads(state_file.read_text()) if state_file.exists() else {"step": 0, "best_val": None, "log": []}
start_dir = checkpoints / "last" if state["step"] else init_dir
print(f"step {state['step']} of {args.steps}, adapter from {start_dir}, {len(val_rows)} held-out rows")

processor, model = load_vlm(args.model, args.dtype, False, None, args.device)
limit_image_tokens(processor, adapter_image_cap(init_dir))
model = load_adapter_trainable(model, str(start_dir))
model.config.use_cache = True  # generation needs the cache; the training forward passes use_cache=False itself
disable_dropout(model)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
scaler = torch.amp.GradScaler(enabled=args.dtype == "float16" and torch.cuda.is_available())


def validate(rows: list[dict]) -> float:
    """Mean F1 to the gold answer of the greedy answers on the held-out rows."""
    model.eval()
    f1s = []
    for row in tqdm(rows, desc="validate"):
        image = Image.open(row["image_path"]).convert("RGB")
        prompt = build_prompt(row["question"], args.prompt_id, row["id"])
        answer = generate_answers(
            processor, model, image, prompt, args.max_new_tokens, do_sample=False, use_cache=True
        )[0]
        f1s.append(f1_one(answer, row["answer"]))
    return statistics.mean(f1s)


def save_best(val_f1: float) -> None:
    """The adapter of models/<name>/: best held-out F1 so far (it starts as the initial adapter)."""
    model.save_pretrained(out)
    processor.save_pretrained(out)  # with the image size cap, so run_vlm.py --adapter sees the same images
    shutil.copy(meta_path(out), out / "train_meta.json")
    state["best_val"] = val_f1


def save_checkpoint() -> None:
    model.save_pretrained(checkpoints / "last")
    state_file.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")


def train_on_group(row: dict) -> dict:
    """Samples a group for one question, scores it, and back-propagates the advantages. Returns the group's rewards."""
    torch.manual_seed(zlib.crc32(row["id"].encode()) + state["step"])
    image = Image.open(row["image_path"]).convert("RGB")
    prompt = build_prompt(row["question"], args.prompt_id, row["id"])
    inputs, completions = sample_group(processor, model, image, prompt, args.group_size, args.max_new_tokens)
    texts = [t.strip() for t in processor.batch_decode(completions, skip_special_tokens=True)]
    rewards = [f1_one(text, row["answer"]) for text in texts]
    advantages = group_advantages(rewards, args.std_floor)
    model.train()
    for completion, advantage in zip(completions, advantages, strict=True):
        if advantage:  # a zero advantage adds nothing to the gradient
            loss = -advantage * mean_logprob(model, inputs, completion) / (args.prompts_per_step * args.group_size)
            scaler.scale(loss).backward()
    return {"mean": statistics.fmean(rewards), "updated": sum(a != 0 for a in advantages)}


if state["best_val"] is None:  # a fresh run: the baseline on the held-out rows, and the initial adapter as the best
    baseline = validate(val_rows)
    print(f"held-out F1 before training {baseline:.4f}")
    save_best(baseline)
    state["log"].append({"step": 0, "val_f1": baseline})
    save_checkpoint()

started = time.time()
progress = tqdm(range(state["step"], args.steps), initial=state["step"], total=args.steps, desc="grpo")
for step in progress:
    if (time.time() - started) / 3600 > args.max_hours:
        print(f"stopped at step {state['step']}: --max-hours {args.max_hours} reached")
        break
    groups = [train_on_group(row) for row in batches[step]]
    if any(g["updated"] for g in groups):  # else no gradient exists (all answers of every group scored the same)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
    optimizer.zero_grad(set_to_none=True)
    state["step"] = step + 1
    entry = {"step": state["step"], "reward": statistics.fmean(g["mean"] for g in groups)}
    state["log"].append(entry)
    progress.set_postfix(reward=f"{entry['reward']:.4f}")
    if state["step"] % args.val_every == 0 or state["step"] == args.steps:
        val_f1 = validate(val_rows)
        state["log"][-1]["val_f1"] = val_f1
        print(f"step {state['step']}: held-out F1 {val_f1:.4f} (best {state['best_val']:.4f})")
        if val_f1 > state["best_val"]:
            save_best(val_f1)
    if state["step"] % args.save_every == 0:
        save_checkpoint()
if "val_f1" not in state["log"][-1]:  # the steps after the last validation (a --max-hours stop)
    val_f1 = validate(val_rows)
    state["log"][-1]["val_f1"] = val_f1
    if val_f1 > state["best_val"]:
        save_best(val_f1)
save_checkpoint()
(out / "train_log.json").write_text(json.dumps(state["log"], indent=1) + "\n", encoding="utf-8")
print(f"done: {out}, best held-out F1 {state['best_val']:.4f}. Next: scripts/run_vlm.py --adapter {args.name}")
