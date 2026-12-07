# data/: data card

The data is not in git (CC BY-NC, and it is large). Only this file is committed.
Download it with `python shared/download_data.py` (see the root README, Setup).

## Name and source

**MMCQA-SemEval27**, the official data of [SemEval-2027 Task 6: MMCultureQA](https://mmcultureqa-semeval27.github.io/),
published by QCRI on Hugging Face: [QCRI/MMCQA-SemEval27](https://huggingface.co/datasets/QCRI/MMCQA-SemEval27).
We use only the English track for the MENA region (`qa/mena/*_en.jsonl`, `sqa/mena/*_en.jsonl`).

## License and terms of use

**CC BY-NC.** Non-commercial use with attribution. Because of this we do not commit the data, transcripts (`asr/`)
or model answers (`preds/`) to this repo, and our MIT code license does not cover them.
Citation: use the one the organizers give on the task website (to add once the task paper is out).

## How to get it

```bash
cp .env.example .env               # put a Hugging Face read token in HF_TOKEN
python shared/download_data.py dev devtest train
python shared/download_data.py --list   # what files the dataset has right now
```

Check: `load_split("sqa", "dev")` returns 1000 rows and `check_media()` reports 0 missing files.

## Splits

| Split | Examples | Audio (Task 1) | Gold answers |
|---|---:|---|---|
| train | 10,000 | synthetic (TTS) | yes |
| dev | 1,000 | synthetic (TTS) | yes |
| devtest | 1,000 | synthetic (TTS) | no (score by uploading to EvalAI, eval.qcri.org) |
| test | released 10.01.2027 | real recordings | no |

## Schema

One JSON object per line.

| Field | Type | Description |
|---|---|---|
| `id` | str | SHA-256 of the image. Not unique: one image can have several questions, so `load_split()` adds `row_idx` |
| `image` | str | `images/<id>.jpg`, unpacked from `images_mena_{split}.zip` |
| `question` | str | question text (`qa/`, Task 2) |
| `audio` | str | spoken question (`sqa/`, Task 1), unpacked from `audio_mena_en_{split}.zip` |
| `answer` | str | gold answer, train and dev only |
| `country`, `category`, `subcategory` | str | train only; absent in dev and test |

Layout after download:

```
data/
├── qa/mena/{train,dev,devtest}_en.jsonl
├── sqa/mena/{train,dev,devtest}_en.jsonl
└── archives/{images,audio}/
```

## What is in it

- Gold answers are usually one or two full sentences (median 24 words on dev and train), 94% start with "The",
  26% mention the image, 25% hedge ("likely", "may"). Stats: `results/data_stats.json`, notebook `shared/notebooks/00_EDA.ipynb`.
- Train and dev audio is TTS; the test audio is real speech. Scores on dev overestimate Task 1 on test.

## Personal data

Images can show people (faces at events, markets, ceremonies). We use them only for inference and evaluation,
do not publish them, and do not try to identify anyone.

## Known biases and risks

- Answers are written from one point of view and can flatten differences between MENA countries into one "culture".
- Questions and answers were likely produced with model help; answers may hold mistakes or stereotypes,
  and a model that learns their style can repeat them.
- English only: cultural terms (dishes, places, names) appear in transliteration, which hurts ASR and BERTScore.
- BERTScore rewards answers that sound like the gold style, not only correct ones (see results/experiments.md, prompt `plain` vs `gold_style_v1`).
