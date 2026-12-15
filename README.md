# MMCultureQA (SemEval-2027)

Our system for [SemEval-2027 Task 6: MMCultureQA](https://mmcultureqa-semeval27.github.io/), built as a semester project for the "Artificial Intelligence" course at UCU.

![lint](https://github.com/mohinska/mmculture-qa/actions/workflows/lint.yml/badge.svg)
![license](https://img.shields.io/badge/license-MIT-blue.svg)

## Demo

```bash
make viewer
```

A Streamlit app ([`app/streamlit_app.py`](app/streamlit_app.py)) to look at the dataset and chat with models:
- **Browse runs** shows dev examples with the answers of several runs and their BERTScore F1
- **Chat** asks a model about a dev image or your own

![The viewer: Browse runs and Chat for Task 1 and Task 2](results/demo/demo.gif)

## Team

| | Name | GitHub | Focus |
|:-:|---|---|---|
| <img src="https://github.com/mohinska.png?size=80" width="48" alt="mohinska"/> | Maryna Ohinska | [@mohinska](https://github.com/mohinska) | Task 2, Textual VQA: VLM selection, prompting, fine-tuning |
| <img src="https://github.com/PechenenkoYara.png?size=80" width="48" alt="PechenenkoYara"/> | Yaryna Pechenenko | [@PechenenkoYara](https://github.com/PechenenkoYara) | Task 1, Spoken VQA: ASR, cascade, end-to-end audio models |

**Mentors:** Oleksandr Kosovan, Marta Sumyk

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
| devtest | 1,000 | synthetic (TTS) | no (hidden) |
| test | not yet released  | real recordings | no |

Data structure:

| Field | Description |
|---|---|
| `id` | SHA-256 of the image |
| `image` | path to the image, `images/<id>.jpg` |
| `question` | question text (`Task 2`) |
| `audio` | path to the spoken question (`Task 1`) |
| `answer` | gold answer (absent in `devtest` and `test`) |

Example of data:

```json
{"id": "065bd70c...",
 "image": "images/065bd70c....jpg",
 "question": "What cultural significance do lanterns like the ones shown in the image have in traditional marketplaces?",
 "answer": "Lanterns like these often symbolize hospitality and are commonly used in traditional marketplaces for decoration and lighting, creating a warm and inviting atmosphere. They are particularly prevalent in Middle Eastern and North African cultures."}
```

## Approach

![Approach: Task 1 and Task 2 pipelines](docs/approach.svg)

Task 1 is solved in two ways, so we can compare them:

| Approach | How | Why |
|---|---|---|
| **Cascade** | Whisper turns the audio into text, then the Task 2 VLM answers | simple and reuses the Task 2 model, but ASR errors (names, dishes, places) carry over into the answer |
| **End-to-end** | one multimodal model takes the image and the audio directly | no ASR step, so it may handle cultural terms better |

Comparing either one with Task 2 on the same examples shows how much is lost to speech.

### Candidates

All candidates are open-weight models: **Qwen3-VL 4B and 8B** differ only in size and **Gemma 3 4B** is a different family of the same size as the 4B, so the comparison separates the effect of size from the effect of the model family. **Whisper large-v3-turbo** was the most accurate of the three Whisper sizes we tried, and **Qwen2.5-Omni** is the open model that takes audio directly (the end-to-end setup) and the one used by the official baseline.

| Component | Candidates |
|---|---|
| VLM (Task 2, Task 1 cascade) | Qwen3-VL-8B-Instruct, Qwen3-VL-4B, Gemma 3 4B |
| ASR (Task 1 cascade) | Whisper small.en (244M), medium.en (769M), large-v3-turbo (809M) |
| End-to-end audio model (Task 1) | Qwen2.5-Omni |
| Official reference baseline (not our model) | Qwen2.5-Omni-3B, 4-bit |

## Results

Final Task 2 system (S5): Qwen3-VL-4B-Instruct with the LoRA adapter `lora_rag_r16_n4000` and the `rag_v1` prompt.
Final Task 1 system: the cascade Whisper large-v3-turbo + S5.

| | Dev F1 | Devtest F1 | Devtest rank |
|---|---:|---:|---:|
| **Task 2: Textual VQA** (S5) | 0.8611 | 0.8594 | 24 of 42 |
| **Task 1: Spoken VQA** (cascade with S5) | 0.8596 | 0.8582 | 10 of 17 |

Every run, with its verdict: [`results/experiments.md`](results/experiments.md). Dev numbers are on the fixed 200-item
subset (`n=200, seed=0`), devtest on all 1,000 items; a difference below 0.005 F1 on dev is noise.

### Task 2: Textual VQA

#### Systems

Each system adds one thing to the one before it.

| ID | System | Prompt | Dev F1 | Devtest F1 | Entity recall |
|---|---|---|---:|---:|---:|
| S0 | Qwen2.5-Omni-3B, 4-bit: the **organizers' baseline**  | official | 0.7396 (n=1000) | - | 0.384 (n=1000) |
| S1 | Qwen3-VL-4B-Instruct, zero-shot | plain | 0.7328 | - | 0.599 |
| S2 | S1 with the gold-style prompt | gold_style_v1 | 0.7914 | 0.7947 | 0.511 |
| S3 | S2 with few-shot examples and a length target | fewshot_length_v1 | 0.8245 | - | 0.668 |
| S4 | Qwen3-VL-4B-Instruct + LoRA on 4,000 train rows (`lora_r16_n4000`) | gold_style_v1 | 0.8571 | 0.8571 | 0.642 |
| **S5** | **S4 trained and answered with 3 retrieved train rows in the prompt (`lora_rag_r16_n4000`): the final system** | rag_v1 | **0.8611** | **0.8594** | 0.643 |

Also tried, with no reliable gain (dev F1, against 0.7914 for S2 and 0.8571 for S4):

- Qwen3-VL-8B (0.7881) and Gemma 3 4B (0.7690) with the gold-style prompt.
- All 10,000 train rows instead of 4,000 (0.8573).
- MBR over 9 candidates (0.8622), rejection sampling on its own best answers (0.8619) and GRPO with BERTScore F1 as the
  reward (0.8627 on dev, 0.8592 on devtest): all within noise of S5.

The two halves of S3 on their own: the length target 0.7995, few-shot examples 0.8117.

#### Entity recall

BERTScore compares meaning, so an answer about the wrong landmark scores almost as high as the right one. Entity recall
checks the facts: the share of the cultural entities in the gold answer (places, landmarks, peoples, languages, events,
organizations, persons) that the model's answer names too. The entities come from spaCy NER; those already in the question are left out, because a model can copy them.

#### What Task 2 showed

- The prompt matters more than the model: `gold_style_v1` adds 0.06 F1 to every model, and the 8B model does not help.
- LoRA on 4,000 train rows adds another 0.03 by teaching the style of the gold answers. Retrieval adds +0.004 (noise).

#### Leaderboard situation, Task 2 (EvalAI devtest, 42 entries, 2026-12-14)

| Devtest | BERTScore-F1 | BLEU | ROUGE-L |
|---|---:|---:|---:|
| Top (rank 1) | 0.8839 | 38.98 | 0.581 |
| Median of the 42 entries | 0.8640 | 33.71 | 0.529 |
| **Ours (rank 24 of 42)** | **0.8594** | 32.26 | 0.517 |
| Organizers' baseline (question copy, rank 41) | 0.7070 | 5.98 | 0.247 |

### Task 1: Spoken VQA

#### Systems

The same systems behind the speech recognition: Whisper large-v3-turbo, then the VLM answers the transcript.

| ID | System | Prompt | Dev F1 | Devtest F1 | WER |
|---|---|---|---:|---:|---:|
| S0 | Qwen2.5-Omni-3B end-to-end, 4-bit: the **organizers' baseline** | official | 0.7382 | - | - |
| S2 + Whisper | cascade: Whisper + S2 | gold_style_v1 | 0.7912 | 0.7936 | 0.0092 |
| **S5 + Whisper** | **cascade: Whisper + S5: the final system** | rag_v1 | **0.8596** | **0.8582** | 0.0092 |

Also tried, with no gain (dev F1, against 0.7912 for the S2 cascade):

- Qwen3-VL-8B in the cascade (0.7856).
- The end-to-end model with our prompt (0.7433), and with its answers cut at the first newline (0.7547).
- Audio with white noise at 10 dB SNR (0.7903) and speech 10% faster (0.7910), as robustness checks.

#### What Task 1 showed

- ASR is not the bottleneck: WER is 0.9% on dev, and the cascade is 0.001 F1 below the text question on devtest.
- With the same gold-style prompt the cascade beats the end-to-end model by +0.048.
- The train and dev audio is synthetic and the test audio is real, so the numbers may not carry over.

#### Leaderboard situation, Task 1 (EvalAI devtest, 17 entries, 2026-12-15)

| Devtest | BERTScore-F1 | BLEU | ROUGE-L |
|---|---:|---:|---:|
| Top (rank 1) | 0.8824 | 36.93 | 0.557 |
| Median of the 17 entries | 0.8620 | 33.34 | 0.523 |
| **Ours (rank 10 of 17)** | **0.8582** | 31.72 | 0.513 |
| Organizers' baseline (question copy, rank 17) | 0.7070 | 5.98 | 0.247 |

#### ASR models on `dev`

| Whisper model | Parameters | Corpus WER | Questions transcribed exactly | Questions with a lost name |
|---|---:|---:|---:|---:|
| small.en | 244M | 0.90% | 90.6% | 19 |
| medium.en | 769M | 0.70% | 92.3% | 16 |
| **large-v3-turbo** (used in the cascade) | 809M | **0.69%** | **92.3%** | **15** |

## Quick start

Needs Python 3.12.

1. Clone the repo:

   ```bash
   git clone https://github.com/mohinska/mmculture-qa.git
   cd mmculture-qa
   ```

2. Create `.venv` with requirements, dev tools, hooks and `.env` (copied from `.env.example`, which explains each variable):

   ```bash
   make setup
   ```

3. Download the data into [`data/`](data/) (requires `HF_TOKEN`):

   ```bash
   python scripts/download_data.py dev devtest train
   ```

4. Download the runs from the Hub:

   ```bash
   python scripts/hub_sync.py pull "preds/t2_text_dev_*"
   ```

5. Score them into [`results/`](results/):

   ```bash
   make reproduce
   ```

6. Open the viewer at http://localhost:8501 ([Demo](#demo)):

   ```bash
   make viewer
   ```

   **Browse runs** shows the scored runs example by example. **Chat** asks the model, with the final adapter if you pull it:

   ```bash
   python scripts/hub_sync.py pull-adapter lora_rag_r16_n4000
   ```

   The sidebar lists what this machine lacks (data, runs, scores, adapters) and downloads it with one button.

## Repository structure

```
mmculture-qa/
├── src/mmcqa/            # the package: common/ (both tasks), t1_speech/, t2_text/
├── scripts/              # command-line entry points: data, runs, training, scoring, submission
├── notebooks/            # 0* shared, 1* Task 1, 2* Task 2
├── app/                  # Streamlit viewer and chat (make viewer)
├── tests/                # pytest, no data or GPU needed
├── results/              # metrics per run (results/README.md) and experiments.md
├── docs/                 # proposal, slides, poster, approach diagram, hub.md
├── utils/                # organizers' code, unchanged
├── data/README.md        # data card (the data itself is gitignored)
├── models/README.md      # where the adapters are (Hugging Face Hub)
├── requirements.txt, requirements-dev.txt, pyproject.toml, Makefile
├── .github/workflows/lint.yml, .env.example, LICENSE, CITATION.cff
│
│   local, gitignored:
└── data/, asr/, preds/, index/, models/, submissions/
```

## Reproducibility

- **Seed:** dev subsets use `load_split(..., n=200, seed=0)`; generation is greedy, so reruns give the same answers.
- **Versions:** Python 3.12, packages pinned in [`requirements.txt`](requirements.txt); the official scorer is vendored in
  [`utils/official_scorer/`](utils/official_scorer/), its BERTScore model is pinned to a Hub revision.
- **OS tested on:** Kaggle and Colab (Linux) for generation, macOS for scoring; CI lints on Ubuntu.
  The viewer also runs on an Intel Mac (torch 2.2.2): Chat answers on the CPU without BERTScore F1.
- **Runtime:** 200 dev items on Kaggle 15 min, LoRA on 4,000 rows 0.77 h, scoring seconds on a Mac CPU.
- **Known limitations:** 200 dev items and one seed, so differences under ~0.005 F1 are noise; test audio is real, train
  and dev audio is synthetic.

## Development

Lint, what CI runs:

```bash
make lint
```

Auto-fix formatting:

```bash
ruff check --fix . && ruff format .
```

Tests ([`tests/`](tests/)):

```bash
make test
```

Pre-commit hooks (installed by `make setup`) run the same checks on every commit.

## AI usage

| Tool | Used for | How the result was checked |
|---|---|---|
| Claude (Claude Code) | code in [`src/mmcqa/`](src/mmcqa/), [`scripts/`](scripts/), [`notebooks/`](notebooks/) and [`app/`](app/) | read and run by the author of each file; scores cross-checked with the official scorer and format checker |
| Claude (Claude Code) | drafts of the README, data card and experiment log | edited by hand; every number checked against `results/<task>/*.json` |

**What we didn't delegate:** the choice of models, prompts and fine-tuning settings, from the dev numbers; which
experiments to run and when to stop; the error analysis and what follows from it; the submissions to EvalAI; and what the
report says. Claude wrote and refactored code and drafted text; we read, ran and corrected it, and we are responsible
for the results.

## Contribution statement

| Member | Contribution | Responsible for |
|---|---|---|
| Maryna Ohinska | 50% | Task 2: `mmcqa/t2_text/`, VLM baselines and prompts, `mmcqa/common/` data loading, metrics, official scorer wrapper, submission, EDA, README |
| Yaryna Pechenenko | 50% | Task 1: `mmcqa/t1_speech/`, ASR comparison, cascade and end-to-end runs, speech vs text analysis |

Both members agree with the above distribution.

## License and citation

| | License | Notes |
|---|---|---|
| Code (this repo) | MIT, see [`LICENSE`](LICENSE) | except [`utils/official_scorer/`](utils/official_scorer/) and [`utils/format_checker/`](utils/format_checker/), copied from the organizers |
| Data | CC BY-NC, see [`data/README.md`](data/README.md) | not in this repo; non-commercial use only |
| Fine-tuned adapters (public on the Hub) | non-commercial, inherit the data's terms | see [`models/README.md`](models/README.md) |
| Text, poster, slides | CC BY 4.0 | |

Cite this repo with [`CITATION.cff`](CITATION.cff). Cite the data as the organizers ask on the task website.

## Acknowledgments

- The SemEval-2027 Task 6 organizers (QCRI) for the data, the official scorer and the baseline.
- The authors of the open models we build on: Qwen3-VL and Qwen2.5-Omni (Qwen), Whisper (OpenAI), Gemma 3 and SigLIP 2
  (Google).
- Hugging Face for the Hub, `transformers` and `peft`; spaCy for the entity recognition; Kaggle and Colab for the GPUs.
- [`ucu-ai-course/project-template`](https://github.com/ucu-ai-course/project-template) for the repository layout.
