---
title: MMCultureQA Task 2 viewer
emoji: 🔎
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 8501
pinned: false
---

Predictions viewer of the MMCultureQA (SemEval-2027 Task 6) Task 2 runs: one dev example at a time, with the answers
and BERTScore F1 of several runs. Code: `app/streamlit_app.py` of https://github.com/mohinska/mmculture-qa, fetched at
every start (Settings > Restart this Space picks up new code). New runs: the "Pull new runs from the Hub" button.

The "Ask a model" page needs torch, transformers and peft and a GPU (a GPU or ZeroGPU Space): this free CPU Space
installs only the viewer packages, so the page shows an error there. Use it locally (`make viewer`).

Private: the images are MMCQA-SemEval27 data (CC BY-NC), not for redistribution.

Settings > Variables and secrets: secret `HF_TOKEN` (read token of a team member who accepted the dataset terms),
variable `HF_RUNS_REPO` (e.g. `<org>/mmcqa-runs`), optional `MMCQA_BRANCH` (default `main`).
