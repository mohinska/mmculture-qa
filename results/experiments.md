# Experiment log

Every run, including the ones we dropped. Numbers are from `results/<task>/*.json` (official scorer, BERTScore F1 with the
leaderboard model). Dev runs use the same 200-item subset (`n=200, seed=0`) unless `n` says otherwise.
New run = new row and a new results file; nothing is overwritten.

## Task 2: Textual VQA

| Run | n | BERTScore F1 | BLEU | ROUGE-L | Verdict |
|---|---:|---:|---:|---:|---|
| Qwen2.5-Omni-3B 4-bit, official prompt (organizers' baseline) | 1000 | 0.7396 | 9.67 | 0.251 | **baseline bar** |
| Qwen3-VL-4B-Instruct, `plain` | 200 | 0.7328 | 5.61 | 0.233 | rejected: below baseline, answers too long for the gold style |
| Qwen3-VL-4B-Instruct, `gold_style_v1` | 200 | **0.7914** | 16.63 | 0.323 | **selected** |
| Qwen3-VL-8B-Instruct, `plain` | 200 | 0.7249 | 5.22 | 0.210 | rejected |
| Qwen3-VL-8B-Instruct, `gold_style_v1` | 200 | 0.7881 | 16.38 | 0.328 | rejected: 2x the size, no gain over 4B |
| Gemma 3 4B (bfloat16), `plain` | 200 | 0.7070 | 5.06 | 0.204 | rejected |
| Gemma 3 4B (bfloat16), `gold_style_v1` | 200 | 0.7690 | 10.22 | 0.273 | rejected: same size as Qwen3-VL-4B, 0.02 lower |

All runs: Kaggle T4 x2, greedy, float16 unless noted, `notebooks/20_baselines.ipynb` on the `src/mmcqa` code.

### Submissions (`devtest`, scored on EvalAI)

| Run | n | BERTScore F1 | BLEU | ROUGE-L | Note |
|---|---:|---:|---:|---:|---|
| Qwen3-VL-4B-Instruct, `gold_style_v1` | 1000 | **0.7947** | 16.10 | 0.330 | first submission; dev 0.7914 (n=200) holds on devtest |

Run with `notebooks/22_devtest_submission.ipynb`; result copied into `results/t2_text/` by hand.

**Takeaways.** The prompt matters more than the model: `gold_style_v1` (one or two sentences, about 20-30 words, like
the gold answers) adds 0.06 F1 to every model; with `plain` the answers are 2-3x longer (median 66-71 words vs 24-34).
Size did not help (8B ≤ 4B), family did (Qwen3-VL > Gemma 3). The best run beats the official baseline by 0.05.

## Task 1: Spoken VQA

### ASR (Whisper, dev, n=1000)

| Date | Model | Corpus WER | Exact transcripts | Verdict |
|---|---|---:|---:|---|
| 2026-10-25 | whisper-small.en | 0.90% | 90.6% | rejected |
| 2026-10-25 | whisper-medium.en | 0.70% | 92.3% | rejected: same as turbo, slower |
| 2026-10-23 | whisper-large-v3-turbo | 0.69% | 92.3% | **selected** |

### Answers

| Date | Run | n | BERTScore F1 | Verdict |
|---|---|---:|---:|---|
| 2026-10-24 | End-to-end: Qwen2.5-Omni-3B 4-bit, official prompt (organizers' baseline) | 200 | 0.7382 | **baseline bar** |
| 2026-10-24 | End-to-end: same answers cut at the first newline | 200 | 0.7547 | kept as post-processing idea |
| 2026-10-23 | Cascade: turbo + Qwen3-VL-4B, `gold_style_v1` | 200 | **0.7912** | **selected** |
| 2026-10-24 | Cascade: turbo + Qwen3-VL-8B, `gold_style_v1` | 200 | 0.7856 | rejected (as in Task 2) |

**Takeaways.** On TTS audio the cascade loses almost nothing to speech (0.7915 text vs 0.7912 speech for 4B): WER is
under 1%. The real test audio will be harder, so this gap is a lower bound.

## Next

- Few-shot prompting with train examples
- LoRA fine-tuning on train (tracking: `mmcqa/common/tracking.py`)
- Audio augmentation and our own recordings for Task 1
