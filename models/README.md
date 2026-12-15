# models/

Model weights are not in git (`models/*` is gitignored; only this file is committed).

## What we use

Base checkpoints from the Hugging Face Hub, loaded by name, so there is nothing to store here:

| Role | Checkpoint |
|---|---|
| VLM (Task 2, Task 1 cascade) | `Qwen/Qwen3-VL-4B-Instruct` |
| ASR | `openai/whisper-large-v3-turbo` (`mlx-community/...` on Apple Silicon) |
| End-to-end baseline | `Qwen/Qwen2.5-Omni-3B` (4-bit) |

## Our adapters (Task 2, all on `Qwen/Qwen3-VL-4B-Instruct`, public on the Hub)

| Adapter | Trained how | Prompt | Dev F1 (n=200) | Devtest F1 |
|---|---|---|---:|---:|
| `lora_r16_n4000` | LoRA, 4,000 train rows | `gold_style_v1` | 0.8571 | 0.8571 |
| `lora_rag_r16_n4000` (**final**) | the same, with 3 retrieved train rows in the prompt | `rag_v1` | 0.8611 | 0.8594 |
| `lora_rag_rs_r16_n4000` | the final one, continued on its own best answers (rejection sampling) | `rag_v1` | 0.8619 | not submitted |
| `lora_rag_grpo_r16_n4000` | the final one, then GRPO with BERTScore F1 as the reward | `rag_v1` | 0.8627 | 0.8592 |
| `lora_r16_n10000` | LoRA, all 10,000 rows (a check, not used) | `gold_style_v1` | 0.8573 | not submitted |

The two self-training adapters are within noise of the final one (about +-0.005 on dev), so the final one stays; see
[`results/experiments.md`](../results/experiments.md). Each is `mohinska/mmcqa-<name>`.

## Fine-tuned weights (LoRA)

- `scripts/train_lora.py --name <name>` (on Kaggle, [`notebooks/24_lora_train.ipynb`](../notebooks/24_lora_train.ipynb)) writes the LoRA adapter, not the
  merged model, to `models/<name>/`: `adapter_model.safetensors`, `adapter_config.json`, the processor (with the
  image size cap used in training) and `train_meta.json` (all training settings, git commit). The same settings are
  in `models/<name>.meta.json`; a rerun under the same name with other settings stops with an error.
- `models/<name>/checkpoints/` holds the last two training checkpoints, only for resuming; do not upload them.
- Answer with it: `scripts/run_vlm.py --model Qwen/Qwen3-VL-4B-Instruct --adapter <name>`. The preds file name gets
  `-<name>` after the model name.
- The notebooks upload the adapter to its own public repo `mohinska/mmcqa-<name>`
  (`python scripts/hub_sync.py push-adapter <name>`, without `checkpoints/`); get it with
  `python scripts/hub_sync.py pull-adapter <name>` (docs/hub.md).
- Put the Hub id and the commit hash in [`results/experiments.md`](../results/experiments.md) next to the run's score.

Model card checklist for each uploaded adapter:

- [ ] base model and its license
- [ ] training data: MMCQA-SemEval27 train (CC BY-NC), so the adapter is **non-commercial** too
- [ ] hyperparameters, seed, git commit of this repo
- [ ] dev BERTScore F1 and the baseline it beats
- [ ] limitations: English only, MENA only, TTS training audio
