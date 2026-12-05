# models/

Model weights are not in git (`models/*` is gitignored; only this file is committed).

## What we use now

Only off-the-shelf checkpoints from the Hugging Face Hub, loaded by name, so there is nothing to store here:

| Role | Checkpoint |
|---|---|
| VLM (Task 2, Task 1 cascade) | `Qwen/Qwen3-VL-4B-Instruct` |
| ASR | `openai/whisper-large-v3-turbo` (`mlx-community/...` on Apple Silicon) |
| End-to-end baseline | `Qwen/Qwen2.5-Omni-3B` (4-bit) |

## Fine-tuned weights (LoRA, planned)

- Train on Kaggle, save the LoRA adapter (not the merged model) to `models/<run-name>/` locally.
- Upload to the Hugging Face Hub as a **private** repo: `huggingface-cli upload <user>/mmcqa-<run-name> models/<run-name>`.
- Put the Hub id and the commit hash in `results/experiments.md` next to the run's score.

Model card checklist for each uploaded adapter:

- [ ] base model and its license
- [ ] training data: MMCQA-SemEval27 train (CC BY-NC), so the adapter is **non-commercial** too
- [ ] hyperparameters, seed, git commit of this repo
- [ ] dev BERTScore F1 and the baseline it beats
- [ ] limitations: English only, MENA only, TTS training audio
