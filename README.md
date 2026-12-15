# MMCultureQA (SemEval-2027)

Our system for [SemEval-2027 Task 6: MMCultureQA](https://mmcultureqa-semeval27.github.io/), built as a semester project for the "Artificial Intelligence" course at UCU.

![lint](https://github.com/mohinska/mmculture-qa/actions/workflows/lint.yml/badge.svg)
![license](https://img.shields.io/badge/license-MIT-blue.svg)

## Demo

```bash
make viewer
```

A Streamlit app (`app/streamlit_app.py`) to look at the dataset and at how the models answer: **Browse runs** shows dev
examples with the answers of several runs and their BERTScore F1, **Chat** asks a model about a dev image or your own
(Task 1 with a spoken question). Whatever is missing on your machine can be downloaded from the sidebar (docs/hub.md).

![The viewer: Browse runs and Chat for Task 1 and Task 2](results/demo/demo.gif)

## Team

| | Name | GitHub | Focus |
|:-:|---|---|---|
| <img src="https://github.com/mohinska.png?size=80" width="48" alt="mohinska"/> | Maryna Ohinska | [@mohinska](https://github.com/mohinska) | Task 2, Textual VQA: VLM selection, prompting, fine-tuning |
| <img src="https://github.com/PechenenkoYara.png?size=80" width="48" alt="PechenenkoYara"/> | Yaryna Pechenenko | [@PechenenkoYara](https://github.com/PechenenkoYara) | Task 1, Spoken VQA: ASR, cascade, end-to-end audio models |

## Problem and motivation

Vision-language models describe what is in a picture well, but they often miss what it means locally: the name of a
dish, why a lantern hangs in a market, which holiday a ceremony belongs to. MMCultureQA tests exactly that, for MENA
countries, and asks the question both as text and as speech. The spoken version matters because the people who would
ask such questions often speak rather than type, and cultural terms (names, dishes, places) are where speech
recognition fails most. We measure how much a strong open VLM knows, how much prompting and fine-tuning add, and how
much is lost when the question arrives as audio.

### Task

Given an image and a question about it, generate a short open-ended answer. The questions need local cultural knowledge, not only what is visible in the image.

| Task | Input | Output |
|---|---|---|
| **Task 1: Spoken VQA** | image + spoken question (audio) | short text answer |
| **Task 2: Textual VQA** | image + text question | short text answer |

- **Track:** QA in English for MENA countries.
- **Metrics:**
  - BERTScore F1 `official`, leaderboard metric
  - BLEU `official`
  - ROUGE-L `official`
  - Coverage `official`
  - WER (for Task 1 ASR)

## Data

Full data card (license, schema, personal data, biases): [`data/README.md`](data/README.md).

Source: [QCRI/MMCQA-SemEval27](https://huggingface.co/datasets/QCRI/MMCQA-SemEval27) on Hugging Face.

| Split | Examples | Audio (Task 1) | Gold answers |
|---|---:|---|---|
| train | 10,000 | synthetic (TTS) | yes |
| dev | 1,000 | synthetic (TTS) | yes |
| devtest | 1,000 | synthetic (TTS) | no (answers are hidden, score by uploading) |
| test | released 10.01.2027 | real recordings | no |

Each example is one JSON line:

| Field | Description |
|---|---|
| `id` | SHA-256 of the image |
| `image` | path to the image, `images/<id>.jpg` |
| `question` | question text (Task 2) |
| `audio` | path to the spoken question (Task 1, replaces `question`) |
| `answer` | gold answer (absent in devtest and test) |

Example (`qa/mena/dev_en.jsonl`):

```json
{"id": "065bd70c...",
 "image": "images/065bd70c....jpg",
 "question": "What cultural significance do lanterns like the ones shown in the image have in traditional marketplaces?",
 "answer": "Lanterns like these often symbolize hospitality and are commonly used in traditional marketplaces for decoration and lighting, creating a warm and inviting atmosphere. They are particularly prevalent in Middle Eastern and North African cultures."}
```

Gold answers are often a full sentence or two (median 24 words on dev), not a single word. That matters for BERTScore and for how we prompt. Details: `notebooks/00_EDA.ipynb`.

Layout after `download_data.py`:

```
data/
├── qa/mena/{train,dev,devtest}_en.jsonl     # Task 2: image + text question
├── sqa/mena/{train,dev,devtest}_en.jsonl    # Task 1: image + audio question
└── archives/
    ├── images/                               # unpacked from images_mena_{split}.zip
    └── audio/                                # unpacked from audio_mena_en_{split}.zip
```

## Approach

```mermaid
flowchart LR
    SQA("Task 1: Spoken VQA<br/>image + audio question")
    QA("Task 2: Textual VQA<br/>image + text question")
    ASR("ASR<br/>Whisper")
    TR("transcript")
    VLM("VLM")
    E2E("audio-capable<br/>multimodal model")
    A1("Cascade<br/>answer")
    A2("Text<br/>answer")
    A3("End-to-end<br/>answer")
    EV("BERTScore F1")
    WER("WER")

    SQA -->|audio| ASR --> TR --> VLM
    SQA -->|image| VLM
    QA --> VLM
    VLM --> A1
    VLM --> A2
    SQA -->|image + audio| E2E --> A3
    A1 --> EV
    A2 --> EV
    A3 --> EV
    ASR -.->|vs text question| WER

    classDef t1 fill:#C2175B,color:#fff,stroke-width:0
    classDef t2 fill:#007AFF,color:#fff,stroke-width:0
    classDef mid fill:#989898,color:#fff,stroke-width:0
    classDef metric fill:#F7F7F7,color:#000,stroke-width:0
    class SQA t1
    class QA t2
    class ASR,TR,VLM,E2E,A1,A2,A3 mid
    class EV,WER metric
```

Task 1 is solved in two ways, so we can compare them:

| Approach | How | Why |
|---|---|---|
| **Cascade** | Whisper turns the audio into text, then the Task 2 VLM answers | simple and reuses the Task 2 model, but ASR errors (names, dishes, places) carry over into the answer |
| **End-to-end** | one multimodal model takes the image and the audio directly | no ASR step, so it may handle cultural terms better |

Comparing either one with Task 2 on the same examples shows how much is lost to speech.

### Candidates

All candidates are open-weight models that fit on a Kaggle T4 x2: **Qwen3-VL 4B and 8B** differ only in size and **Gemma 3 4B** is a different family of the same size as the 4B, so the comparison separates the effect of size from the effect of the model family. **Whisper large-v3-turbo** was the most accurate ASR we tried, and **Qwen2.5-Omni** is the open model that takes audio directly (the end-to-end setup) and the one used by the official baseline.

| Component | Candidates |
|---|---|
| VLM (Task 2, Task 1 cascade) | Qwen3-VL-8B-Instruct, Qwen3-VL-4B, Gemma 3 4B |
| ASR (Task 1 cascade) | Whisper large-v3-turbo |
| End-to-end audio model (Task 1) | Qwen2.5-Omni |
| Official reference baseline (not our model) | Qwen2.5-Omni-3B, 4-bit |

## Results

Numbers below come from `results/<task>/*.json` (official scorer). Most runs use the fixed dev subset
`n=200, seed=0`; the Task 2 official baseline row is on all 1000. The **official baseline** (Qwen2.5-Omni-3B) is the bar
to beat. The **final** Task 2 system is Qwen3-VL-4B-Instruct with the LoRA adapter `lora_rag_r16_n4000` (trained on 4,000
train rows with retrieved similar train rows in the prompt) and the `rag_v1` prompt: dev 0.8611, devtest 0.8594. The plain
LoRA `lora_r16_n4000` with `gold_style_v1` is the main adapter without retrieval. MBR and the two self-training runs are in
the table; none of them is a reliable gain. The Task 1 cascade uses the same base model with `gold_style_v1`.
Every run: [`results/experiments.md`](results/experiments.md).

Weights and runs are public on the Hugging Face Hub (`docs/hub.md`): the adapters
[`mohinska/mmcqa-lora_r16_n4000`](https://huggingface.co/mohinska/mmcqa-lora_r16_n4000) and
[`mohinska/mmcqa-lora_rag_r16_n4000`](https://huggingface.co/mohinska/mmcqa-lora_rag_r16_n4000) (the final one), the two
self-training adapters `mmcqa-lora_rag_rs_r16_n4000` and `mmcqa-lora_rag_grpo_r16_n4000` (no gain, kept for the record), and
the Task 2 runs [`mohinska/mmcqa-runs`](https://huggingface.co/datasets/mohinska/mmcqa-runs). The notebooks that made them:
[24 LoRA](notebooks/24_lora_train.ipynb), [25 retrieval](notebooks/25_rag.ipynb),
[26 LoRA with retrieval](notebooks/26_lora_rag_train.ipynb), [27 MBR](notebooks/27_mbr.ipynb),
[28 rejection sampling](notebooks/28_rejection_sampling.ipynb), [29 GRPO](notebooks/29_grpo.ipynb),
[22 devtest submission](notebooks/22_devtest_submission.ipynb).

### Systems compared (the list used everywhere)

The README, the slides and the poster show these six systems, with these names and IDs, and nothing else. Every other
run is in the full list below and in [`results/experiments.md`](results/experiments.md). Each system adds one thing to
the one before it; the weights and prompts are in [`models/README.md`](models/README.md).

| ID | System | Prompt | Dev F1 | Devtest F1 | Entity recall |
|---|---|---|---:|---:|---:|
| S0 | Qwen2.5-Omni-3B, 4-bit: the organizers' baseline (not our model) | official | 0.7396 (n=1000) | - | 0.384 (n=1000) |
| S1 | Qwen3-VL-4B-Instruct, zero-shot | plain | 0.7328 | - | 0.599 |
| S2 | S1 with the gold-style prompt | gold_style_v1 | 0.7914 | 0.7947 | 0.511 |
| S3 | S2 with few-shot examples and a length target | fewshot_length_v1 | 0.8245 | - | 0.668 |
| S4 | Qwen3-VL-4B-Instruct + LoRA on 4,000 train rows (`lora_r16_n4000`) | gold_style_v1 | 0.8571 | 0.8571 | 0.642 |
| **S5** | **S4 trained and answered with 3 retrieved train rows in the prompt (`lora_rag_r16_n4000`): the final system** | rag_v1 | **0.8611** | **0.8594** | 0.643 |

Task 1 uses the same systems behind the speech recognition (Whisper large-v3-turbo, then the VLM answers the transcript):

| ID | System | Dev F1 | Devtest F1 | WER |
|---|---|---:|---:|---:|
| S0 | Qwen2.5-Omni-3B end-to-end, the organizers' baseline | 0.7382 | - | - |
| S2 + Whisper | cascade with S2 | 0.7912 | 0.7936 | 0.0092 |
| **S5 + Whisper** | **cascade with S5: the final Task 1 system** | **0.8596** | **0.8582** | 0.0092 |

Also tried, with no reliable gain (one line on a slide, never as a system): Qwen3-VL-8B (0.7881 with `gold_style_v1`,
twice the size of S2, no gain), Gemma 3 4B (0.7690), all 10,000 train rows instead of 4,000 (0.8573), MBR over 9 candidates
(0.8622, +0.005 over greedy), rejection sampling (0.8619) and GRPO (0.8627 on dev, 0.8592 on devtest). Dev numbers are on
the fixed 200-item subset (`n=200, seed=0`), devtest on all 1,000 items; a difference below 0.005 F1 on dev is noise.

### Task 2: all runs on `dev` (full list)

The rows with an ID are the systems above. Entity recall (strict) is explained [below](#entity-recall-beyond-bertscore).

| ID | Model | Prompt | BERTScore-F1 | BLEU | ROUGE-L | Entity recall |
|---|---|---|---:|---:|---:|---:|
| S1 | Qwen3-VL-4B-Instruct | plain | 0.7328 | 5.61 | 0.233 | 0.599 |
| S2 | Qwen3-VL-4B-Instruct | gold_style_v1 | 0.7914 | 16.63 | 0.323 | 0.511 |
| | Qwen3-VL-4B-Instruct | length_v1 | 0.7995 | 17.62 | 0.348 | 0.577 |
| | Qwen3-VL-4B-Instruct | fewshot_v1 | 0.8117 | 20.01 | 0.364 | 0.634 |
| S3 | Qwen3-VL-4B-Instruct | fewshot_length_v1 | 0.8245 | 23.17 | 0.402 | 0.668 |
| S4 | Qwen3-VL-4B-Instruct + LoRA (4,000 rows) | gold_style_v1 | 0.8571 | 32.05 | 0.503 | 0.642 |
| | Qwen3-VL-4B-Instruct + LoRA (10,000 rows) | gold_style_v1 | 0.8573 | 32.05 | 0.504 | 0.642 |
| S5 | Qwen3-VL-4B-Instruct + LoRA trained with retrieval (4,000 rows) | rag_v1 | 0.8611 | 33.24 | 0.516 | 0.643 |
| | the same, then trained on its own best answers (rejection sampling) | rag_v1 | 0.8619 | 32.69 | 0.519 | 0.607 |
| | the same, then GRPO with BERTScore F1 as the reward | rag_v1 | 0.8627 | 33.25 | 0.514 | 0.590 |
| | Qwen3-VL-4B-Instruct + LoRA (10,000 rows), MBR over 9 candidates | gold_style_v1 | **0.8622** | 32.11 | 0.514 | 0.636 |
| | Qwen3-VL-8B-Instruct | plain | 0.7249 | 5.22 | 0.210 | 0.560 |
| | Qwen3-VL-8B-Instruct | gold_style_v1 | 0.7881 | 16.38 | 0.328 | 0.567 |
| | Gemma 3 4B | plain | 0.7070 | 5.06 | 0.204 | 0.523 |
| | Gemma 3 4B | gold_style_v1 | 0.7690 | 10.22 | 0.273 | 0.501 |
| S0 | Qwen2.5-Omni-3B (official baseline, n=1000) | official | 0.7396 | 9.67 | 0.251 | 0.384 |

### Task 2 results on `devtest` (EvalAI leaderboard)

Scored by the organizers on EvalAI (hidden answers, all 1000 items).

| Model | Prompt | BERTScore-F1 | BLEU | ROUGE-L |
|---|---|---:|---:|---:|
| Qwen3-VL-4B-Instruct | gold_style_v1 | 0.7947 | 16.10 | 0.330 |
| Qwen3-VL-4B-Instruct + LoRA (rank 16) | gold_style_v1 | 0.8571 | 32.05 | 0.513 |
| Qwen3-VL-4B-Instruct + LoRA trained with retrieval (rank 16) | rag_v1 | **0.8594** | 32.26 | 0.517 |
| the same, then GRPO with BERTScore F1 as the reward | rag_v1 | 0.8592 | 32.47 | 0.516 |

**What Task 2 showed.** The prompt matters more than the model (`gold_style_v1` adds 0.06 F1 to every model; size did not
help, 8B <= 4B), and LoRA fine-tuning on 4,000 train rows adds another 0.03 by teaching the style of the gold answers (all
10,000 rows give the same). Retrieved train rows in the prompt, used in training too, add +0.004 on dev and +0.002 on devtest
(not significant on dev). MBR over 9 candidates gives +0.005 on dev. Training the adapter on its own best answers
(rejection sampling, +0.0008) and GRPO with the metric as the reward (+0.0016 on dev, -0.0002 on devtest) are noise. The
final system (rank 24 of 42 on the devtest leaderboard) is 0.025 below the top (0.8839) and 0.12 above the official baseline on dev. Details and
verdicts of every run: [`results/experiments.md`](results/experiments.md).

![Task 2: dev F1 of each step of our system](results/t2_text/t2_results.png)

The figure is made by `python scripts/plot_t2_results.py` from `results/t2_text/`. Where the final system stands on the
devtest leaderboard (EvalAI, 42 entries on 2026-12-14; all scores in `results/t2_text/devtest_leaderboard_2026-12-14.csv`,
ranks only, no team names):

| Devtest | BERTScore-F1 | BLEU | ROUGE-L |
|---|---:|---:|---:|
| Top (rank 1) | 0.8839 | 38.98 | 0.581 |
| Median of the 42 entries | 0.8640 | 33.71 | 0.529 |
| **Ours (rank 24 of 42)** | **0.8594** | 32.26 | 0.517 |
| Organizers' baseline (question copy, rank 41) | 0.7070 | 5.98 | 0.247 |
| Lowest (rank 42) | 0.3373 | 0.00 | 0.000 |

### Entity recall: beyond BERTScore

BERTScore compares meaning, so an answer about the wrong landmark scores almost as high as the right one. Entity recall
checks the facts: the cultural entities (places, landmarks, peoples, languages, events, organizations, persons) of the
gold answer that the model's answer names too. The entities come from spaCy NER (`en_core_web_sm`) on the gold answer;
those already in the question are left out, because a model can copy them. **Strict** counts an entity only when all its
words are in the answer ("Burj Khalifa"); **lenient** counts it when half of its words are ("Khalifa Tower"). The
numbers above are strict. Only the examples whose gold has entities count: about half of dev (100 of 200 for `n=200`).
It is written to `results/t2_text/<run>.entity.json` by `python scripts/entity_recall.py`.

What it shows on `dev`:

- The gold-style prompt (S1 to S2) adds 0.06 BERTScore F1 but not entities: entity recall goes from 0.599 to 0.511
  (paired 90% interval -0.18..0.00). The gain of the prompt is the style of the answer, not knowledge.
- Few-shot examples with a length target (S2 to S3) and the LoRA (S2 to S4) are where entities come back: +0.157
  (90% interval +0.08..+0.23) and +0.132 (+0.05..+0.22).
- Retrieval (S4 to S5) adds 0.00 entity recall (-0.06..+0.06), as little as it adds F1.
- Rejection sampling and GRPO, which look +0.001 on F1, lose entities (0.607 and 0.590 against 0.643): training on the
  metric makes answers closer in style, not more factual.
- Typical misses are real errors BERTScore hardly sees: the answer says Palmyra, Syria where the gold has the Amman
  Citadel in Jordan, or the flag of Sudan where the gold has Yemen.

Limits: with about 100 scored examples a difference below 0.05 is noise, and the small spaCy model mislabels some names
(a name tagged as a person) and misses concepts without capital letters. Matching is by words, so a synonym or another
spelling counts as a miss. For a stronger check, run it on the full `dev` (2,000 items).

### Task 1 results on `dev`

| System | BERTScore-F1 | WER |
|---|---:|---:|
| **Cascade: Whisper large-v3-turbo + Qwen3-VL-4B-Instruct + LoRA `lora_rag_r16_n4000`, `rag_v1` (final Task 2 system)** | **0.8596** | 0.0092 |
| Cascade: Whisper large-v3-turbo + Qwen3-VL-4B-Instruct, `gold_style_v1` | 0.7912 | 0.0092 (0.0069 on all 1000) |
| Cascade: the same, on all 1000 dev items | 0.7930 | 0.0069 |
| Cascade: the same, audio with white noise at 10 dB SNR | 0.7903 | 0.0217 |
| Cascade: the same, speech 10% faster | 0.7910 | 0.0095 |
| Cascade: Whisper large-v3-turbo + Qwen3-VL-8B-Instruct, `gold_style_v1` | 0.7856 | 0.0092 |
| End-to-end: official Qwen2.5-Omni-3B baseline (4-bit) | 0.7382 | - |
| End-to-end: the same answers cut at the first newline (our post-processing) | 0.7547 | - |
| End-to-end: Qwen2.5-Omni-3B (4-bit), our `run_e2e.py`, official instruction | 0.7382 | - |
| End-to-end: Qwen2.5-Omni-3B (4-bit), our `run_e2e.py`, `gold_style_v1` instruction | 0.7433 | - |

### Task 1 results on `devtest` (EvalAI leaderboard)

Scored by the organizers on EvalAI (hidden answers, all 1000 items). Each Task 2 row is the system above it with
the text question, for comparison.

| System | BERTScore-F1 | BLEU | ROUGE-L | WER |
|---|---:|---:|---:|---:|
| **Cascade: Whisper large-v3-turbo + Qwen3-VL-4B-Instruct + LoRA `lora_rag_r16_n4000`, `rag_v1` (final)** | **0.8582** | 31.72 | 0.513 | 0.0080 |
| Task 2 (text question): the same system | 0.8594 | 32.26 | 0.517 | - |
| Cascade: Whisper large-v3-turbo + Qwen3-VL-4B-Instruct, `gold_style_v1` | 0.7936 | 15.95 | 0.329 | 0.0080 |
| Task 2 (text question): Qwen3-VL-4B-Instruct, `gold_style_v1` | 0.7947 | 16.10 | 0.330 | - |

ASR models on `dev`

| Whisper model | Parameters | Corpus WER | Questions transcribed exactly | Questions with a lost name |
|---|---:|---:|---:|---:|
| small.en | 244M | 0.90% | 90.6% | 19 |
| medium.en | 769M | 0.70% | 92.3% | 16 |
| **large-v3-turbo** (used in the cascade) | 809M | **0.69%** | **92.3%** | **15** |

_(to fill in: results figure, e.g. F1 by category or speech vs text by WER bin, from `results/`)_

### Plan

```mermaid
flowchart LR
    A("Zero-shot<br/>baselines") --> B("Prompting<br/>and few-shot") --> C("LoRA fine-tuning<br/>on train") --> D("Retrieval in<br/>prompt and training") --> E("MBR, rejection sampling,<br/>GRPO: no reliable gain") --> F("Final configs<br/>and test submission")

    classDef step fill:#F7F7F7,color:#000,stroke-width:0
    class A,B,C,D,E,F step
```

For Spoken VQA, the train and dev audio is synthetic while the test audio is real, so later work includes audio augmentation (noise, speed, reverb) and testing on our own recordings.

## Quick start

Needs Python 3.11 or 3.12 (`brew install python@3.12` on a Mac): faster-whisper depends on onnxruntime, which
has no wheels for Python 3.15 yet. `make setup` uses `python3.12` (`make setup PYTHON=python3.11` for 3.11).

1. Clone the repo:

   ```bash
   git clone https://github.com/mohinska/mmculture-qa.git
   cd mmculture-qa
   ```

2. Create `.venv` with requirements, dev tools, pre-commit hooks and `.env` (copied from `.env.example`):

   ```bash
   make setup
   ```

3. Put your Hugging Face read token into `HF_TOKEN` in `.env`, then activate the venv (again in every new terminal;
   after that `python` is the venv's 3.12):

   ```bash
   source .venv/bin/activate
   ```

4. Download the data into `data/` (needs `HF_TOKEN`; add `--task qa` for Task 2 only, without audio):

   ```bash
   python scripts/download_data.py dev devtest train
   ```

5. Run the unit tests (no data needed):

   ```bash
   make test
   ```

6. Download dev and score `preds/t2_text_dev_en_*.jsonl` into `results/`:

   ```bash
   make reproduce
   ```

7. Browse the scored dev preds side by side (Streamlit):

   ```bash
   make viewer
   ```

Predictions are generated on Kaggle (see Running models) and are not in the repo, so `make reproduce` scores the
preds files you have locally. To score one file:

```bash
make reproduce PREDS=preds/<file>.jsonl
```

## Repository structure

```
mmculture-qa/
├── src/mmcqa/                # the package (pip install -e .), imported as mmcqa.*
│   ├── common/               #   used by both tasks
│   │   ├── data.py           #     paths, load_split(), jsonl helpers, data checks, run meta
│   │   ├── metrics.py        #     wer(), evaluate() (wraps the official scorer)
│   │   └── hub.py            #     preds/, asr/, index/ and LoRA adapters on the Hugging Face Hub
│   ├── t2_text/              #   Task 2, Textual VQA
│   │   ├── entity_recall.py  #     entity recall: cultural entities of the gold answer named in the answer (spaCy NER)
│   │   ├── prompts.py        #     plain, gold_style_v1, official, length_v1, fewshot_v1, fewshot_length_v1, rag_v1, rag_length_v1, rag_wiki_v1
│   │   ├── fewshot.py        #     nearest train questions: few-shot examples and answer length
│   │   ├── rag.py            #     nearest train rows by image (SigLIP 2) + question: rag_* prompts
│   │   ├── knowledge.py      #     Wikipedia summaries of entities closest to the image: rag_wiki_v1
│   │   ├── lora.py           #     LoRA setup and the answer-only-loss collator for train_lora.py
│   │   ├── selftrain.py      #     rows, targets and advantages for rejection sampling and GRPO
│   │   ├── grpo.py           #     GRPO: sample a group of answers, log-probability of one
│   │   ├── missing.py        #     what the viewer lacks on this machine, one download for all of it
│   │   ├── viewer.py         #     gold + answers + per-example F1 of several runs, for app/
│   │   └── vlm.py            #     load_vlm(), answer_vlm(): shared with the Task 1 cascade
│   └── t1_speech/            #   Task 1, Spoken VQA
│       └── speech.py         #     ASR backends, WER, cascade inputs, speech vs text analysis
├── scripts/                  # command-line entry points
│   ├── download_data.py      #   Hugging Face → data/
│   ├── hub_sync.py           #   push/pull run outputs and adapters to/from our public HF repos
│   ├── run_vlm.py            #   Task 2: VLM on a split → preds/ (Kaggle); --adapter for a fine-tuned one
│   ├── train_lora.py         #   Task 2: LoRA fine-tuning on train → models/<name>/ (Kaggle)
│   ├── run_rejection_sampling.py  # Task 2: best-of-k own answers per unseen train question → targets
│   ├── train_grpo.py         #   Task 2: GRPO with BERTScore F1 as the reward → models/<name>/
│   ├── build_image_index.py  #   Task 2: image embeddings for rag_* prompts → index/ (Kaggle)
│   ├── build_wiki_kb.py      #   Task 2: Wikipedia knowledge base for rag_wiki_v1 → index/ (Kaggle)
│   ├── entity_recall.py      #   Task 2: entity recall of dev runs → results/t2_text/*.entity.json
│   ├── run_asr.py            #   Task 1: Whisper → asr/
│   ├── run_cascade.py        #   Task 1: transcript + image → VLM → preds/ (Kaggle)
│   └── make_submission.py    #   preds → prediction.zip + official format check
├── app/streamlit_app.py      # Task 2 predictions viewer (make viewer)
├── notebooks/                # 0* shared, 1* Task 1, 2* Task 2
│   ├── 00_EDA.ipynb
│   ├── 10_asr_whisper.ipynb
│   ├── 11_cascade.ipynb
│   ├── 12_speech_vs_text.ipynb
│   ├── 20_baselines.ipynb    #   zero-shot baselines, scoring
│   ├── 21_error_analysis.ipynb  # F1 by question type, length
│   ├── 22_devtest_submission.ipynb  # best system on devtest, EvalAI upload
│   ├── 23_fewshot_length.ipynb  # few-shot and answer-length prompts
│   ├── 24_lora_train.ipynb   #   LoRA fine-tuning on train, then dev answers with the adapter
│   ├── 25_rag.ipynb          #   retrieval by image + question and Wikipedia background, base and LoRA
│   ├── 26_lora_rag_train.ipynb  # LoRA trained with the rag_v1 prompt
│   ├── 27_mbr.ipynb          #   MBR: best of several sampled answers, LoRA, dev
│   ├── 28_rejection_sampling.ipynb  # train the retrieval LoRA on its own best answers
│   └── 29_grpo.ipynb         #   GRPO on the retrieval LoRA, reward = BERTScore F1
├── utils/                    # organizers' code, unchanged: official_scorer/, format_checker/
├── tests/                    # pytest: data loading, WER, submission format, no copied code
├── results/                  # metrics per run, one folder per task (see results/README.md), experiments.md
├── docs/                     # proposal/, slides/, poster/, hub.md (where runs are saved)
├── data/README.md            # data card (the data itself is gitignored)
├── models/README.md          # where fine-tuned weights go (Hugging Face Hub)
├── requirements.txt          # runtime
├── requirements-dev.txt      # ruff, pytest, pre-commit
├── pyproject.toml            # package, ruff and pytest settings
├── Makefile                  # setup, reproduce, lint, test
├── .github/workflows/lint.yml
├── LICENSE, CITATION.cff
├── .env.example
│
│   local, gitignored:
├── data/                     # dataset (except data/README.md)
├── asr/                      # ASR transcripts
├── preds/                    # model answers
├── index/                    # image embeddings for retrieval
└── submissions/              # prediction.zip
```

## Usage

### Setup

Without `make`, step by step. Clone the repo:

```bash
git clone https://github.com/mohinska/mmculture-qa.git
cd mmculture-qa
```

Create and activate the venv (Python 3.11 or 3.12):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the requirements and the `mmcqa` package from `src/` (editable):

```bash
pip install -r requirements.txt
pip install -e .
```

Create `.env` and fill it in (see the table below):

```bash
cp .env.example .env
```

Run `source .venv/bin/activate` again in every new terminal (or select `.venv` as the Jupyter kernel). Without it,
`python` is not found or is the system one.

| `.env` variable | Meaning |
|---|---|
| `HF_TOKEN` | Hugging Face token ([settings/tokens](https://huggingface.co/settings/tokens)); write access to upload runs |
| `MMCQA_ROOT` | folder that contains `data/`. Empty = repo folder |
| `MMCQA_OUT` | where `asr/` and `preds/` are written. Empty = same as `MMCQA_ROOT` |
| `HF_RUNS_REPO_TASK1`, `HF_RUNS_REPO_TASK2` | the runs repos on the Hub, one per task, e.g. `<HF user>/mmcqa-runs` ([docs/hub.md](docs/hub.md)); `push` sends each file to the repo of its task, `pull` reads from both. Empty = no sync. On Kaggle and Colab add `HF_RUNS_REPO` (one repo for both tasks) in Secrets |

Download data. Everything (train, dev, devtest, both tasks):

```bash
python scripts/download_data.py train dev devtest
```

Task 2 only (no audio):

```bash
python scripts/download_data.py train dev devtest --task qa
```

Full syntax:

```text
python scripts/download_data.py [SPLITS ...] [--task {qa,sqa,all}] [--no-media] [--list]
```

| Argument | Values | Default | Meaning |
|---|---|---|---|
| `SPLITS` | `train`, `dev`, `devtest` (one or more) | `dev` | which splits to download |
| `--task` | `qa` | `all` | Task 2: qa jsonl + images |
| | `sqa` | | Task 1: sqa jsonl + images + audio (+ qa jsonl as WER reference) |
| | `all` | | both tasks |
| `--no-media` | | off | jsonl only, skip image / audio zips |
| `--list` | | off | only list files in the dataset repo, download nothing |

### Running models

Generation runs on Kaggle (GPU T4 x2). Every run is saved on the Hugging Face Hub, not in git: the notebooks push
their preds and adapters to their own Hub repos with `scripts/hub_sync.py`, and `python scripts/hub_sync.py pull` brings
them to `preds/` locally ([docs/hub.md](docs/hub.md)).

Import `notebooks/20_baselines.ipynb` (Task 2) or `notebooks/11_cascade.ipynb` (Task 1); they clone the repo, run `pip install -e .` (the package; Kaggle already has the heavy dependencies) and run:

The commands below use the dev subset of 200 items (`--split dev --n 200`); change `<...>` before running.

**Task 2, zero-shot or few-shot** (`notebooks/20_baselines.ipynb`):

```bash
python scripts/run_vlm.py --model Qwen/Qwen3-VL-4B-Instruct --prompt-id gold_style_v1 --split dev --n 200
```

**Task 2, LoRA** (`notebooks/24_lora_train.ipynb`). Train the adapter:

```bash
python scripts/train_lora.py --name <name> --n 4000
```

Then answer with it:

```bash
python scripts/run_vlm.py --model Qwen/Qwen3-VL-4B-Instruct --adapter <name> --split dev --n 200
```

**Task 2, retrieval by image** (`notebooks/25_rag.ipynb`). Build the image index once:

```bash
python scripts/build_image_index.py --splits train dev devtest
```

Then use a `rag_*` prompt:

```bash
python scripts/run_vlm.py --model Qwen/Qwen3-VL-4B-Instruct --prompt-id rag_v1 --split dev --n 200
```

**Task 2, Wikipedia background** (needs Internet). Build the knowledge base once:

```bash
python scripts/build_wiki_kb.py
```

Then use `rag_wiki_v1`:

```bash
python scripts/run_vlm.py --model Qwen/Qwen3-VL-4B-Instruct --prompt-id rag_wiki_v1 --split dev --n 200
```

**Task 1, ASR:**

```bash
python scripts/run_asr.py --model <asr-model> --split dev --n 200
```

**Task 1, cascade:**

```bash
python scripts/run_cascade.py --model <hf-id> --prompt-id gold_style_v1 --split dev --n 200
```

Prompts other than `plain` and `gold_style_v1` need the train jsonl:

```bash
python scripts/download_data.py train --task qa --no-media
```

Download `preds/`, then score locally. Options: `--model`, `--prompt-id` (`plain` | `gold_style_v1` | `length_v1` | `fewshot_v1` | `fewshot_length_v1` | `rag_v1` | `rag_length_v1` | `rag_wiki_v1`; `official` only for Qwen2.5-Omni; all but `plain` and `gold_style_v1` need the train jsonl, `rag_*` also the image index, `rag_wiki_v1` also `build_wiki_kb.py`), `--split`, `--n` (default 200, `0` = all), `--dtype`, `--load-4bit`; `run_cascade.py` adds `--asr`, `run_asr.py` takes `--backend`.

### Scoring

Scoring runs locally, in its own venv, apart from the VLM stack. Use the venv from Setup.

Score one preds file with `evaluate(preds_path, "dev")` from `mmcqa.common.metrics` (see `notebooks/20_baselines.ipynb`, section Scoring):

```bash
make reproduce PREDS=preds/<file>.jsonl
```

All `t2_text` dev preds files at once:

```bash
make reproduce
```

Entity recall of every Task 2 dev run (needs spaCy, `pip install -r requirements.txt`):

```bash
python scripts/entity_recall.py
```

### Submitting

1. Run the model on the split to submit (devtest or test) with `--n 0` (all items), see Running models.
2. Write `submissions/<name>/prediction.zip` and run the official format checker:

   ```bash
   python scripts/make_submission.py --preds preds/<file>.jsonl
   ```

### Outputs

| File | What it is |
|---|---|
| `preds/*.jsonl` | answers, one official submission row per line: `{"id", "answer", "lang"}`. Task, split, model and prompt are in the file name only. |
| `preds/*.meta.json` | run settings: model id, prompt id, max_new_tokens, dtype, 4-bit, git commit, date. Copied into the result as `run` |
| `preds/*.scores.jsonl` | per-example official BERTScore: `id, p, r, f1` |
| `results/<task>/*.json` | official scorer output (`submission_result`) plus our own summary keys: `bertscore_f1`, `bleu`, `n`, `preds` |
| `results/t2_text/*.entity.json` | entity recall of the run (strict, lenient) and the NER settings |

**Intel Mac.** PyTorch has no wheel newer than 2.2.2 for macOS x86_64, so `requirements.txt` picks `torch==2.2.2`,
`torchvision==0.17.2` and `numpy<2` there (environment markers: `pip install -r requirements.txt` chooses by itself, Python
3.12 at most). The viewer's Browse page works as everywhere. The Chat page runs the model on the CPU (slow) and shows answers
without BERTScore F1, because transformers loads the scorer's `.bin` checkpoint only with torch >= 2.6; scoring runs
(`make reproduce`) need an Apple Silicon Mac, Kaggle or Colab. Not tried on a real Intel Mac: the packages resolve for it,
nothing more is checked.

## Reproducibility

- **Seed:** dev subsets come from `load_split(..., n=200, seed=0)` over sorted ids, so Task 1 and Task 2 score the same
  200 items. Generation is greedy (`do_sample=False`, Whisper `num_beams=1`), so reruns give the same answers on the same hardware.
- **Scoring:** the organizers' scorer is vendored unchanged in `utils/official_scorer/`; the BERTScore model
  (`jhu-clsp/mmBERT-base`) is pinned to a fixed Hub revision, and `transformers`, `bert_score`, `sacrebleu` are pinned
  in `requirements.txt` to the leaderboard worker's versions. Each `results/<task>/*.json` stores the scorer model, revision and date.
- **Environments:** generation and training on Kaggle (Linux, 2x T4) and Colab (T4); scoring, analysis and the viewer on
  macOS (Apple Silicon; the viewer also runs on an Intel Mac, see below). Python 3.12 locally and in CI, 3.13 on Kaggle and Colab.
- **Runtime:** Qwen3-VL-4B, `gold_style_v1`, dev n=200 on Kaggle T4 x2: 15 min (4.5 s per item). LoRA training on 4,000 rows: 0.77 h on Colab. MBR over 9 candidates
  for 200 items: 53 min on a T4. Scoring 200 answers with the official scorer: seconds on a Mac CPU.
- **Known limitations:** most numbers are on 200 dev items and one seed, so differences under ~0.005 F1 are noise;
  train and dev audio is synthetic, test audio is real; package versions, OS and git commit are not yet written into
  `results/<task>/*.json`.

## Development

Lint, the same check CI runs (`.github/workflows/lint.yml`):

```bash
make lint
```

Auto-fix lint and formatting:

```bash
ruff check --fix . && ruff format .
```

Tests (`tests/`: data loading, WER, submission format, no copied code):

```bash
make test
```

`make setup` installs pre-commit hooks that run the same checks on every commit.

## AI usage

| Tool | Used for | How the result was checked |
|---|---|---|
| Claude (Claude Code) | coding assistant for code in `src/mmcqa/`, `scripts/`, `notebooks/` and `app/` | read and run by the author of each file; scores cross-checked with the official scorer and format checker |
| Claude (Claude Code) | drafts of README, data card and experiment log | edited by hand; every number checked against `results/<task>/*.json` |

**What we didn't delegate:** the choice of models, prompts and fine-tuning settings, and the selected configuration (from
the dev numbers); which experiments to run and when to stop; conduting error analysis and deciding what follows from it
(for example, dropping Wikipedia entity retrieval once the analysis showed that the loss is in the wording and the
specificity of answers, not in recognising the place); the submissions to EvalAI; and what the report says. Claude wrote and refactored code and drafted text; we read, ran and
corrected it. The authors ran all experiments and are responsible for the results and the submission.

## Contribution statement

| Member | Contribution | Responsible for |
|---|---|---|
| Maryna Ohinska | 50% | Task 2: `mmcqa/t2_text/`, VLM baselines and prompts, `mmcqa/common/` data loading, metrics, official scorer wrapper, submission, EDA, README |
| Yaryna Pechenenko | 50% | Task 1: `mmcqa/t1_speech/`, ASR comparison, cascade and end-to-end runs, speech vs text analysis |

Both members agree with the above distribution.

## License and citation

| | License | Notes |
|---|---|---|
| Code (this repo) | MIT, see [`LICENSE`](LICENSE) | except `utils/official_scorer/` and `utils/format_checker/`, copied from the organizers |
| Data | CC BY-NC, see [`data/README.md`](data/README.md) | not in this repo; non-commercial use only |
| Fine-tuned adapters (public on the Hub) | non-commercial, inherit the data's terms | see [`models/README.md`](models/README.md) |
| Text, poster, slides | CC BY 4.0 | |

Cite this repo with [`CITATION.cff`](CITATION.cff). Cite the data as the organizers ask on the task website.

## Acknowledgments

The SemEval-2027 Task 6 organizers (QCRI) for the data, the official scorer and the baseline. Repository layout
follows [`ucu-ai-course/project-template`](https://github.com/ucu-ai-course/project-template). Thanks to the course
instructors and our mentor for feedback.
