# results/

Small metric files, committed with the code that produced them. Predictions (`preds/`) and transcripts (`asr/`) stay local.

```
results/
├── README.md, experiments.md     # this file; log of every run (by hand)
├── t2_text/                      # Task 2, Textual VQA
├── t1_speech_cascade/            # Task 1, ASR transcript -> VLM
├── t1_speech_e2e/                # Task 1, end-to-end audio model
├── asr/                          # Task 1, WER of each Whisper model
├── t1_vs_t2/                     # Task 1 cascade vs Task 2 on the same ids
└── eda/                          # dataset statistics
```

Answer scores keep the name of their preds file: `preds/<name>.jsonl` -> `results/<task>/<name>.json`
(`result_path()` in `mmcqa/common/data.py`). The task folder is the first part of the name.

| File | Written by | What it is |
|---|---|---|
| `t2_text/t2_text_{split}_en_{model}_{prompt}.json` | `evaluate()` in `mmcqa/common/metrics.py` | official scorer output for Task 2 (BERTScore F1/P/R, BLEU, ROUGE-L, coverage) plus flat keys `bertscore_f1`, `n`, `date`, scorer model and revision |
| `t2_text/t2_text_devtest_en_{model}_{prompt}.json` | by hand, from EvalAI My Submissions | devtest leaderboard score of a submission (answers are hidden, so no local scoring) |
| `t2_text/devtest_leaderboard_{date}.csv` | by hand, from the EvalAI leaderboard | devtest scores of all 42 entries on that day (rank, BERTScore F1, BLEU, ROUGE-L, our row flagged; no team names) |
| `t1_speech_cascade/devtest_leaderboard_{date}.csv` | by hand, from the EvalAI leaderboard | the same for Task 1: all 17 entries on that day |
| `t2_text/t2_text_dev_en_{model}_{prompt}.entity.json` | [`scripts/entity_recall.py`](../scripts/entity_recall.py) | entity recall: the share of the cultural entities of the gold answer (spaCy NER, `en_core_web_sm`) that the answer names, strict and lenient, with the NER settings; only examples whose gold has entities count |
| [`t2_text/t2_results.png`](t2_text/t2_results.png) | [`scripts/plot_t2_results.py`](../scripts/plot_t2_results.py) | Task 2 figure for the README: dev F1 of each step |
| [`t2_text/t2_results_poster.png`](t2_text/t2_results_poster.png), [`eda/answer_length_by_system.png`](eda/answer_length_by_system.png) | [`scripts/plot_poster_figures.py`](../scripts/plot_poster_figures.py) | poster figures (3:1, 300 dpi, 20 pt text at 13.5 x 4.5 in): Task 2 steps; answer length of gold, zero-shot and the final speech system on the 200 dev ids |
| `t1_speech_cascade/t1_speech_cascade_{split}_en_{asr}+{model}_{prompt}.json` | `evaluate()` | same, Task 1 cascade (ASR transcript → VLM) |
| `t1_speech_e2e/t1_speech_e2e_{split}_en_{model}_{prompt}.json` | `evaluate()` | same, Task 1 end-to-end audio model. `+firstline` = answers cut at the first newline |
| `asr/asr_{split}_en_{asr}.json` | `asr_summary()` in `mmcqa/t1_speech/speech.py` (notebook 10) | corpus and mean WER, share of exact transcripts |
| `t1_vs_t2/t1_vs_t2_{split}_{asr}+{model}_{prompt}.json` | notebook 12 (`join_t1_t2()` in `mmcqa/t1_speech/speech.py`) | Task 2 vs Task 1 cascade F1 on the same ids |
| `t1_vs_t2/t1_vs_t2_wer_bins_*.{json,png}` | `wer_bin_table()` (notebook 12) | the same gap split by WER bin |
| [`eda/data_stats.json`](eda/data_stats.json) | [`notebooks/00_EDA.ipynb`](../notebooks/00_EDA.ipynb) | answer length and style stats for train and dev |
| [`experiments.md`](experiments.md) | by hand | log of every run |

`n` in each file is the number of scored items: most dev runs use the fixed subset `load_split(..., n=200, seed=0)`.
