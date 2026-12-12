# Runs, adapters and the viewer on the Hugging Face Hub

Everything a run writes lives in private repos of the team's Hugging Face **organization** (a user's private repo
cannot be shared; an organization's private repos are readable by all its members). Free orgs get 100 GB of private
storage, far more than we need.

| What | Where on the Hub | Local / Kaggle path |
|---|---|---|
| preds + `.meta.json` + `.scores.jsonl`, ASR transcripts, image index | dataset repo `ucu-mmculture/mmcqa-runs` | `preds/`, `asr/`, `index/` under `MMCQA_OUT` |
| one LoRA adapter | model repo `ucu-mmculture/mmcqa-<name>` | `models/<name>/` (without `checkpoints/`) |
| predictions viewer | Space `ucu-mmculture/mmcqa-viewer` (Docker, from `space/`) | `make viewer` |

Every upload is a commit, so the older versions of each file stay in the repo history (Files and versions > History).
`results/` stays in git, as before.

## Commands

`scripts/hub_sync.py` (code in `src/mmcqa/common/hub.py`), paths relative to `MMCQA_OUT`:

```bash
python scripts/hub_sync.py pull                                   # preds/ and asr/ from the Hub
python scripts/hub_sync.py pull "preds/t2_text_dev_*" "index/*"   # only these files
python scripts/hub_sync.py push preds/<file>.jsonl                # the file + its .meta.json and .scores.jsonl
python scripts/hub_sync.py push preds asr                         # whole folders
python scripts/hub_sync.py push-adapter lora_r16_n4000
python scripts/hub_sync.py pull-adapter lora_r16_n4000
```

A push that would replace a Hub `.jsonl` file by one with fewer ids (an n=200 run over the full one) stops; pull
first, or add `--force`. A pull replaces a local file that differs from the Hub copy.

## Usual loop

1. Kaggle or Colab notebook (`notebooks/22`, `25`-`27`): pulls the adapter and earlier outputs it needs, runs, pushes its preds
   (and adapter) at the end. Secrets: `HF_TOKEN` (write) and `HF_RUNS_REPO`.
2. Locally: `python scripts/hub_sync.py pull`, `make reproduce PREDS=preds/<file>.jsonl` (writes the scores and
   `results/`), then `python scripts/hub_sync.py push preds/<file>.jsonl` to add the scores; commit `results/`.
3. Viewer Space: "Pull new runs from the Hub" in the sidebar.

## One-time setup (done once, by one person)

1. Create an organization: https://huggingface.co/organizations/new (free plan). Invite the teammate: org page >
   Settings > Members > Invite, role `write`.
2. Token: https://huggingface.co/settings/tokens > Create new token > Write (or fine-grained with write access to the
   org's repos and read access to `QCRI/MMCQA-SemEval27`). Put it into `HF_TOKEN` in `.env`.
3. Add `HF_RUNS_REPO=ucu-mmculture/mmcqa-runs` to `.env`, then:

   ```bash
   hf auth login
   hf repo create ucu-mmculture/mmcqa-runs --repo-type dataset --private
   python scripts/hub_sync.py push preds asr
   ```

4. Kaggle: Add-ons > Secrets: `HF_TOKEN`, `HF_RUNS_REPO`. Colab: the key icon, same two names, notebook access on.
5. Viewer Space (the code it runs comes from `main` on GitHub, so push the `space/` and `hub.py` commits first):

   ```bash
   hf repo create ucu-mmculture/mmcqa-viewer --repo-type space --space_sdk docker --private
   python -c "import os; from mmcqa.common import data; from huggingface_hub import HfApi; HfApi().add_space_secret('ucu-mmculture/mmcqa-viewer', 'HF_TOKEN', os.environ['HF_TOKEN'])"
   python -c "from huggingface_hub import HfApi; HfApi().add_space_variable('ucu-mmculture/mmcqa-viewer', 'HF_RUNS_REPO', 'ucu-mmculture/mmcqa-runs')"
   hf upload ucu-mmculture/mmcqa-viewer space . --repo-type space
   ```

   (The two `python -c` lines put the token from `.env` and the runs repo id into the Space's Settings > Variables and
   secrets; the same can be done by hand there.) The commands are for `huggingface_hub` 0.x, which `transformers`
   4.57 needs: in 1.x and later the CLI is `hf repos create` and `hf spaces secrets add`.

   The first start downloads the dev images (about 200 MB), a few minutes. Open it at
   `https://huggingface.co/spaces/ucu-mmculture/mmcqa-viewer` while logged in as an org member.

## For a teammate joining (e.g. Task 1)

1. Accept the org invite (email or https://huggingface.co/notifications).
2. Own token with write access (step 2 above) into `HF_TOKEN` in `.env`, and `HF_RUNS_REPO=ucu-mmculture/mmcqa-runs`.
3. `git pull`, `pip install -r requirements.txt` (keeps `huggingface_hub` below 1.0), then
   `python scripts/hub_sync.py pull`: all team runs land in `preds/` and `asr/`.
4. After a run: `python scripts/hub_sync.py push preds/t1_speech_cascade_dev_en_<model>_<prompt>.jsonl` (or
   `push asr/<split>_en_<model>.jsonl` for transcripts). On Kaggle: the two secrets and a last cell
   `!python scripts/hub_sync.py push preds asr`.
5. Only push your own files: a push replaces the Hub copy of the same name (the history keeps the old one).
