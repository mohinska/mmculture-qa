# Experiment log

Every run, including the ones we dropped. Numbers are from `results/<task>/*.json` (official scorer, BERTScore F1 with the
leaderboard model). Dev runs use the same 200-item subset (`n=200, seed=0`) unless `n` says otherwise.
New run = new row and a new results file; nothing is overwritten.

## Task 2: Textual VQA

| Date | Run | n | BERTScore F1 | BLEU | ROUGE-L | Verdict |
|---|---|---:|---:|---:|---:|---|

The October runs were removed; all Task 2 baselines are re-run from scratch on the `src/mmcqa` code (December 2026).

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
