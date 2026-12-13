# Where runs are saved: the Hugging Face Hub

Every run is saved on the Hugging Face Hub, in repos of the person who ran it (not in git). The Task 2 repos
(`mohinska/mmcqa-runs`, `mohinska/mmcqa-lora_r16_n4000`) are public, so anyone can pull them; they hold only ids, model
answers and adapter weights, no dataset content, and the adapter is CC BY-NC like the training data.
`results/` (the metrics json files) and `results/experiments.md` stay in git, as before.

| What | Where on the Hub | Local / Kaggle path |
|---|---|---|
| preds + `.meta.json` + `.scores.jsonl`, ASR transcripts, image index | dataset repo `mohinska/mmcqa-runs` | `preds/`, `asr/`, `index/` under `MMCQA_OUT` |
| one LoRA adapter (with `train_meta.json` and `train_log.json`, the loss every 5 steps) | model repo `mohinska/mmcqa-<name>` | `models/<name>/` (without `checkpoints/`) |

Every upload is a commit, so the older versions of each file stay in the repo history (Files and versions > History).
Each of us keeps their own runs repo (Task 2: `mohinska/...`, Task 1: the teammate's account). New repos are created
public (anyone can pull them, only the owner can push). What goes in is ids, model answers and adapters, never the
dataset itself. The ASR transcripts in `asr/` are the exception: they repeat the spoken questions, which are CC BY-NC
data, so keep a repo with `asr/` private (`hf repo create ... --private`, or Settings > Change visibility).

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
3. `make viewer`, or the "Missing on this machine" panel in its sidebar (one button downloads what is missing).

## Setup (once per person)

1. Token: https://huggingface.co/settings/tokens > Create new token > Write. Put it into `HF_TOKEN` in `.env`.
   The same account must have accepted the terms of `QCRI/MMCQA-SemEval27` (for `scripts/download_data.py`).
2. Add your task's runs repo to `.env`: `HF_RUNS_REPO_TASK2=<your HF user>/mmcqa-runs` (Task 1: `HF_RUNS_REPO_TASK1=...`).
   Put both lines in `.env` to pull the teammate's runs too; each file is pushed to the repo of its task
   (`t1_*` preds and `asr/` to Task 1, `t2_*` preds and `index/` to Task 2).
3. `pip install -r requirements.txt` keeps `huggingface_hub` below 1.0 (needed by `transformers` 4.57); its CLI is
   `hf repo create` (in 1.x: `hf repos create`). Then create the repo and upload what you have:

   ```bash
   hf auth login
   hf repo create <your HF user>/mmcqa-runs --repo-type dataset
   python scripts/hub_sync.py push preds asr
   ```

   Adapter repos are created by `push-adapter` (public, same owner as the runs repo).
4. Kaggle: Add-ons > Secrets: `HF_TOKEN`, `HF_RUNS_REPO` (the notebooks use one repo; it is the same as your task's
   `HF_RUNS_REPO_TASK<n>`). Colab: the key icon, same two names, notebook access on.

## Task 1 (teammate)

The same steps with your own account: your token, `HF_RUNS_REPO_TASK1=<your HF user>/mmcqa-runs`, `hf repo create` as
in setup step 3. After a run: `python scripts/hub_sync.py push preds/t1_speech_cascade_dev_en_<model>_<prompt>.jsonl`;
on Kaggle add the two secrets and a last cell `!python scripts/hub_sync.py push preds`.

To get the other person's runs, put their repo into your `.env` as well (`HF_RUNS_REPO_TASK2=<Maryna's HF user>/mmcqa-runs`
for Yaryna, `HF_RUNS_REPO_TASK1=<Yaryna's HF user>/mmcqa-runs` for Maryna): `python scripts/hub_sync.py pull` then
downloads from both repos. A repo must be public to be pulled by the other person, so push only `preds` there; the ASR
transcripts repeat the CC BY-NC questions and stay local (or in a second, private repo). One shared repo would need an
HF organization, which we do not use.
