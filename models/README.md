# models/

Model weights are not in git (`models/*` is gitignored; only this file is committed).

## What we use now

Only off-the-shelf checkpoints from the Hugging Face Hub, loaded by name, so there is nothing to store here:

| Role | Checkpoint |
|---|---|
| VLM (Task 2, Task 1 cascade) | `Qwen/Qwen3-VL-4B-Instruct` |
| ASR | `openai/whisper-large-v3-turbo` (`mlx-community/...` on Apple Silicon) |
| End-to-end baseline | `Qwen/Qwen2.5-Omni-3B` (4-bit) |

## Fine-tuned weights (LoRA)

- `scripts/train_lora.py --name <name>` (on Kaggle, `notebooks/24_lora_train.ipynb`) writes the LoRA adapter, not the
  merged model, to `models/<name>/`: `adapter_model.safetensors`, `adapter_config.json`, the processor (with the
  image size cap used in training) and `train_meta.json` (all training settings, git commit). The same settings are
  in `models/<name>.meta.json`; a rerun under the same name with other settings stops with an error.
- `models/<name>/checkpoints/` holds the last two training checkpoints, only for resuming; do not upload them.
- Answer with it: `scripts/run_vlm.py --model Qwen/Qwen3-VL-4B-Instruct --adapter <name>`. The preds file name gets
  `-<name>` after the model name.
- Download `models/<name>/` (without `checkpoints/`) from the Kaggle output into `models/` locally.
- Optional: upload to the Hugging Face Hub as a **private** repo, either `train_lora.py --push-to-hub <user>/mmcqa-<name>`
  (needs an HF token with write access) or `huggingface-cli upload <user>/mmcqa-<name> models/<name> --exclude "checkpoints/*"`.
- Put the Hub id and the commit hash in `results/experiments.md` next to the run's score.

Model card checklist for each uploaded adapter:

- [ ] base model and its license
- [ ] training data: MMCQA-SemEval27 train (CC BY-NC), so the adapter is **non-commercial** too
- [ ] hyperparameters, seed, git commit of this repo
- [ ] dev BERTScore F1 and the baseline it beats
- [ ] limitations: English only, MENA only, TTS training audio
