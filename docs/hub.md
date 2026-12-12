# Where runs are saved: the Hugging Face Hub

Every run is saved on the Hugging Face Hub, in private repos of the person who ran it (not in git, not in wandb).
`results/` (the metrics json files) and `results/experiments.md` stay in git, as before.

| What | Where on the Hub | Local / Kaggle path |
|---|---|---|
| preds + `.meta.json` + `.scores.jsonl`, ASR transcripts, image index | dataset repo `ohinska/mmcqa-runs` | `preds/`, `asr/`, `index/` under `MMCQA_OUT` |
| one LoRA adapter (with `train_meta.json` and `train_log.json`, the loss every 5 steps) | model repo `ohinska/mmcqa-<name>` | `models/<name>/` (without `checkpoints/`) |

Every upload is a commit, so the older versions of each file stay in the repo history (Files and versions > History).
Private repos of a personal account are visible only to their owner, so each of us keeps their own runs repo (Task 2:
`ohinska/...`, Task 1: the teammate's account). Free accounts get 100 GB of private storage.

The predictions viewer runs locally (`make viewer`); its sidebar can pull new runs and adapters from the Hub.

## Commands

`scripts/hub_sync.py` (code in `src/mmcqa/common/hub.py`), paths relative to `MMCQA_OUT`:

```bash
python scripts/hub_sync.py pull                                   # preds/ and asr/ from the Hub
python scripts/hub_sync.py pull "preds/t2_text_dev_*" "index/*"   # only these files
python scripts/hub_sync.py push preds/<file>.jsonl                # the file + its .meta.json and .scores.jsonl
python scripts/hub_sync.py push preds asr                         # whole folders (a missing one is skipped)
python scripts/hub_sync.py push-adapter lora_r16_n4000            # models/<name>/ -> <owner>/mmcqa-<name>
python scripts/hub_sync.py pull-adapter lora_r16_n4000
```

A push that would replace a Hub `.jsonl` file by one with fewer ids (an n=200 run over the full one) stops; pull
first, or add `--force`. A pull replaces a local file that differs from the Hub copy.

## Usual loop

1. Kaggle or Colab notebook (`notebooks/22`, `24`-`27`): pulls the adapter and earlier outputs it needs, runs, pushes
   its preds (and adapter) at the end. Secrets: `HF_TOKEN` (write) and `HF_RUNS_REPO`.
2. Locally: `python scripts/hub_sync.py pull`, `make reproduce PREDS=preds/<file>.jsonl` (writes the scores and
   `results/`), then `python scripts/hub_sync.py push preds/<file>.jsonl` to add the scores; commit `results/`.
3. `make viewer`, or "Pull new runs from the Hub" in its sidebar.

## Setup (once per person)

1. Token: https://huggingface.co/settings/tokens > Create new token > Write. Put it into `HF_TOKEN` in `.env`.
   The same account must have accepted the terms of `QCRI/MMCQA-SemEval27` (for `scripts/download_data.py`).
2. Add `HF_RUNS_REPO=<your HF user>/mmcqa-runs` to `.env` (Task 2: `ohinska/mmcqa-runs`).
3. `pip install -r requirements.txt` keeps `huggingface_hub` below 1.0 (needed by `transformers` 4.57); its CLI is
   `hf repo create` (in 1.x: `hf repos create`). Then create the repo and upload what you have:

   ```bash
   hf auth login
   hf repo create <your HF user>/mmcqa-runs --repo-type dataset --private
   python scripts/hub_sync.py push preds asr
   ```

   Adapter repos are created by `push-adapter` (private, same owner as the runs repo).
4. Kaggle: Add-ons > Secrets: `HF_TOKEN`, `HF_RUNS_REPO`. Colab: the key icon, same two names, notebook access on.

## Task 1 (teammate)

The same steps with your own account: your token, `HF_RUNS_REPO=<your HF user>/mmcqa-runs`, `hf repo create` as in
setup step 3. After a run: `python scripts/hub_sync.py push preds/t1_speech_cascade_dev_en_<model>_<prompt>.jsonl`
or `push asr/<split>_en_<model>.jsonl`; on Kaggle add the two secrets and a last cell
`!python scripts/hub_sync.py push preds asr`.

Each runs repo is visible only to its owner, so a file the other person needs (for example Task 1 preds for a shared
table) is sent to them directly. One shared repo would need an HF organization, which we do not use.
