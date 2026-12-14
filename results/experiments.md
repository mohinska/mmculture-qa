# Experiment log

Every run. Numbers are from `results/<task>/*.json` (official scorer, BERTScore F1 with the
leaderboard model). Dev runs use the same 200-item subset (`n=200, seed=0`) unless `n` says otherwise.
New run = new row and a new results file; nothing is overwritten.

## Task 2: Textual VQA

| Run | n | BERTScore F1 | BLEU | ROUGE-L | Verdict |
|---|---:|---:|---:|---:|---|
| Qwen2.5-Omni-3B 4-bit, official prompt (organizers' baseline) | 1000 | 0.7396 | 9.67 | 0.251 | **baseline bar** |
| Qwen3-VL-4B-Instruct, `plain` | 200 | 0.7328 | 5.61 | 0.233 | rejected: below baseline, answers too long for the gold style |
| Qwen3-VL-4B-Instruct, `gold_style_v1` | 200 | 0.7914 | 16.63 | 0.323 | base for the prompts below |
| Qwen3-VL-8B-Instruct, `plain` | 200 | 0.7249 | 5.22 | 0.210 | rejected |
| Qwen3-VL-8B-Instruct, `gold_style_v1` | 200 | 0.7881 | 16.38 | 0.328 | rejected: 2x the size, no gain over 4B |
| Gemma 3 4B (bfloat16), `plain` | 200 | 0.7070 | 5.06 | 0.204 | rejected |
| Gemma 3 4B (bfloat16), `gold_style_v1` | 200 | 0.7690 | 10.22 | 0.273 | rejected: same size as Qwen3-VL-4B, 0.02 lower |
| Qwen3-VL-4B-Instruct, `length_v1` | 200 | 0.7995 | 17.62 | 0.348 | rejected: +0.008, below few-shot |
| Qwen3-VL-4B-Instruct, `fewshot_v1` | 200 | 0.8117 | 20.01 | 0.364 | rejected: +0.020, below few-shot + length |
| Qwen3-VL-4B-Instruct, `fewshot_length_v1` | 200 | **0.8245** | 23.17 | 0.402 | best without training; superseded by the LoRA below |
| Qwen3-VL-4B-Instruct + LoRA `lora_r16_n4000`, `gold_style_v1` | 200 | **0.8571** | 32.05 | 0.503 | **main adapter**: 4,000 rows are enough; devtest 0.8571 (below) |
| Qwen3-VL-4B-Instruct + LoRA `lora_r16_n10000`, `gold_style_v1` | 200 | 0.8573 | 32.05 | 0.504 | all 10,000 train rows: +0.0002 over 4,000 rows (a tie on n=200), so more data does not help; base of the notebook 25 and 27 dev runs |
| Qwen3-VL-4B-Instruct, `rag_v1` | 200 | 0.8119 | 19.67 | 0.369 | rejected: +0.020 over `gold_style_v1`, below `fewshot_length_v1` |
| Qwen3-VL-4B-Instruct, `rag_length_v1` | 200 | 0.8202 | 22.29 | 0.396 | rejected: below `fewshot_length_v1` |
| Qwen3-VL-4B-Instruct, `rag_wiki_v1` | 200 | 0.8101 | 19.36 | 0.365 | rejected: Wikipedia facts add nothing over `rag_v1` |
| Qwen3-VL-4B-Instruct + LoRA `lora_r16_n10000`, `rag_v1` | 200 | 0.8483 | 30.54 | 0.479 | rejected: -0.009 against the same adapter without retrieval (0.8573) |
| Qwen3-VL-4B-Instruct + LoRA `lora_r16_n10000`, `rag_wiki_v1` | 200 | 0.8490 | 31.12 | 0.479 | rejected: -0.008 against the same adapter without retrieval |
| Qwen3-VL-4B-Instruct + LoRA `lora_r16_n10000`, `gold_style_v1`, MBR over 9 candidates | 200 | **0.8622** | 32.11 | 0.514 | +0.005 over greedy (0.8573), 0.0001 below the 0.8623 bar; best on n=200 |
| Qwen3-VL-4B-Instruct + LoRA `lora_rag_r16_n4000`, `rag_v1` (trained and answered with retrieval) | 200 | 0.8611 | 33.24 | 0.516 | best greedy: +0.004 over the LoRA without retrieval (paired 95% CI -0.002..+0.010, 88 wins / 97 losses: not significant), 0.0011 below MBR8 and 0.0012 below the 0.8623 bar |
| Qwen3-VL-4B-Instruct + LoRA `lora_rag_rs_r16_n4000`, `rag_v1` (rejection sampling on `lora_rag_r16_n4000`) | 200 | 0.8619 | 32.69 | 0.519 | rejected: +0.0008 over its start (paired 95% CI -0.003..+0.005, 72 wins / 62 losses / 66 equal: noise); 580 of 1000 unseen questions had a candidate with F1 >= 0.88, 2.3 h sampling + 0.36 h training on a T4 (`notebooks/28_rejection_sampling.ipynb`) |
| Qwen3-VL-4B-Instruct + LoRA `lora_rag_grpo_r16_n4000`, `rag_v1` (GRPO on `lora_rag_r16_n4000`, reward = BERTScore F1) | 200 | 0.8627 | 33.25 | 0.514 | rejected: +0.0016 over its start (paired 95% CI -0.003..+0.006, 95 wins / 74 losses / 31 equal: noise); 105 of 150 steps in 4 h (2.3 min per step on a T4), held-out F1 0.8557 -> 0.8607 at step 40, then 0.8579 / 0.8585 (`notebooks/29_grpo.ipynb`) |

All runs: Kaggle T4 x2, greedy, float16 unless noted, on the `src/mmcqa` code: baselines in `notebooks/20_baselines.ipynb`,
the `length_v1` and `fewshot*` prompts in `notebooks/23_fewshot_length.ipynb`. `length_v1` asks for about N words, N = median
gold length of the 10 most similar train questions (TF-IDF over the question); `fewshot_v1` adds the 3 most similar train
questions with their gold answers as text (no images); `fewshot_length_v1` does both.
`lora_r16_n4000`: LoRA (rank 16, alpha 32, 1 epoch) on 4,000 train rows (seed 0) with the `gold_style_v1` prompt, loss on
the answer tokens only (`notebooks/24_lora_train.ipynb`).
`lora_r16_n10000`: the same setting on all 10,000 train rows (625 steps instead of 250); only a check that more data does not
help, and the base of the notebook 25 and 27 runs. The main adapters are the 4,000-row ones: `lora_r16_n4000` and
`lora_rag_r16_n4000`.
`lora_rag_r16_n4000`: the `lora_r16_n4000` setting, but each training row has the 3 retrieved train neighbours in its `rag_v1`
prompt (the row itself is never retrieved), so training and answering match (`notebooks/26_lora_rag_train.ipynb`, Colab, 0.77 h
training, 7 min for the 200 answers).
`rag_*`: the `rag_v1` prompt adds the 3 nearest train rows by image (SigLIP2) and question as text, `rag_wiki_v1` also 2
Wikipedia summaries of the closest entities (`notebooks/25_rag.ipynb`, Colab). The LoRA was trained without retrieval,
so retrieval at inference costs about 0.009. MBR (`notebooks/27_mbr.ipynb`, Kaggle, 53 min): greedy plus 8 samples
(T=0.7, top_p=0.9), the candidate with the highest mean BERTScore F1 to the others is the answer; the best of the 9
against the gold would reach 0.8907 (oracle, analysis only), greedy in that run 0.8571.

### Submissions (`devtest`, scored on EvalAI)

| Run | n | BERTScore F1 | BLEU | ROUGE-L | Note |
|---|---:|---:|---:|---:|---|
| Qwen3-VL-4B-Instruct, `gold_style_v1` | 1000 | 0.7947 | 16.10 | 0.330 | first submission; dev 0.7914 (n=200) holds on devtest |
| Qwen3-VL-4B-Instruct + LoRA `lora_r16_n4000`, `gold_style_v1` | 1000 | **0.8571** | 32.05 | 0.513 | team logic-circus (v2), rank 25 on 2026-12-13; dev 0.8571 (n=200) holds on devtest; the top is 0.8839 |
| Qwen3-VL-4B-Instruct + LoRA `lora_rag_r16_n4000`, `rag_v1` | 1000 | **0.8594** | 32.26 | 0.517 | team logic-circus (v3), rank 24 on 2026-12-13; +0.0023 over the plain LoRA (dev +0.004, so the gain is smaller on devtest); the top is 0.8839 |
| Qwen3-VL-4B-Instruct + LoRA `lora_rag_grpo_r16_n4000`, `rag_v1` (GRPO) | 1000 | 0.8592 | 32.47 | 0.516 | team logic-circus, 2026-12-14; -0.0002 against the retrieval LoRA it started from (0.8594): no gain, as dev (+0.0016, noise) suggested |

Run with `notebooks/22_devtest_submission.ipynb`; result copied into `results/t2_text/` by hand.

**Takeaways.** The prompt matters more than the model: `gold_style_v1` (one or two sentences, about 20-30 words, like
the gold answers) adds 0.06 F1 to every model; with `plain` the answers are 2-3x longer (median 66-71 words vs 24-34).
Size did not help (8B ≤ 4B), family did (Qwen3-VL > Gemma 3). Train examples in the prompt add another 0.02, and with a
per-question length target 0.033 (0.8245): the median answer length stays at 24-25 words, but answers follow the gold
length per question more closely (mean gap 6.0 words vs 7.0) and reuse the gold phrasing (BLEU 23.2 vs 16.6). LoRA fine-tuning then adds
0.033 on top (0.8571): it learns the gold style that prompts only approximate; 4,000 rows are as good as 10,000. Retrieved
train rows in the prompt, with the adapter trained on them, add +0.004 on dev (not significant) and +0.0023 on devtest, and
are the **final system** (`lora_rag_r16_n4000`, `rag_v1`: dev 0.8611, devtest 0.8594, rank 24 of 42 on the EvalAI leaderboard on
2026-12-14, top 0.8839, median 0.8640). Retrieval at inference only, without training on it, costs 0.009. MBR adds +0.005 on dev but needs 9
answers per question. Rejection sampling (+0.0008) and GRPO (+0.0016 dev, -0.0002 devtest) did not move the score beyond
noise, so this 4B adapter on these data stays at about 0.86. The final system beats the official baseline by 0.12 on dev
(0.8611 against 0.7396).

## Task 1: Spoken VQA

### ASR (Whisper, dev, n=1000)

| Date | Model | Corpus WER | Exact transcripts | Verdict |
|---|---|---:|---:|---|
| 2026-10-25 | whisper-small.en | 0.90% | 90.6% | rejected |
| 2026-10-25 | whisper-medium.en | 0.70% | 92.3% | rejected: same as turbo, slower |
| 2026-10-23 | whisper-large-v3-turbo | 0.69% | 92.3% | **selected** |

Same model on `devtest` (n=1000, `hf` backend on Kaggle): corpus WER 0.80%, 90.3% exact transcripts.

### Answers

| Date | Run | n | BERTScore F1 | Verdict |
|---|---|---:|---:|---|
| 2026-10-24 | End-to-end: Qwen2.5-Omni-3B 4-bit, official prompt (organizers' baseline) | 200 | 0.7382 | **baseline bar** |
| 2026-10-24 | End-to-end: same answers cut at the first newline | 200 | 0.7547 | kept as post-processing idea |
| 2026-12-14 | End-to-end: Qwen2.5-Omni-3B 4-bit, `e2e_official`, our `run_e2e.py` | 200 | 0.7382 | reproduces the baseline |
| 2026-12-14 | End-to-end: Qwen2.5-Omni-3B 4-bit, `e2e_gold_style_v1` | 200 | 0.7433 | rejected: -0.048 vs cascade |
| 2026-10-23 | Cascade: turbo + Qwen3-VL-4B, `gold_style_v1` | 200 | **0.7912** | **selected** |
| 2026-12-14 | Cascade: turbo + Qwen3-VL-4B, `gold_style_v1`, all of dev (BLEU 15.93, ROUGE-L 0.328) | 1000 | 0.7930 | n=200 subset confirmed |
| 2026-12-14 | Cascade on noisy audio: white noise at 10 dB SNR (`+noise10`), WER 2.17% | 200 | 0.7903 | robustness check |
| 2026-12-14 | Cascade on 10% faster speech (`+speed110`), WER 0.95% | 200 | 0.7910 | robustness check |
| 2026-12-14 | Cascade: turbo + Qwen3-VL-4B + LoRA `lora_rag_r16_n4000`, `rag_v1` (final Task 2 system; BLEU 32.50, ROUGE-L 0.511) | 200 | **0.8596** | **selected**: +0.068 over the cascade without the adapter, Task 2 text twin 0.8611 (-0.0015) |
| 2026-10-24 | Cascade: turbo + Qwen3-VL-8B, `gold_style_v1` | 200 | 0.7856 | rejected (as in Task 2) |

**Takeaways.** The final Task 2 system (LoRA `lora_rag_r16_n4000` with `rag_v1`) carries over to speech almost in
full: 0.8596 against 0.8611 with the text question, 153 of 200 answers identical (`notebooks/16_cascade_lora_rag.ipynb`).
Most of the other 47 follow small transcript changes (case, punctuation, a split or joined word); 5 differ with the
same question text (GPU noise).

On TTS audio the cascade loses almost nothing to speech (0.7914 text vs 0.7912 speech for 4B): WER is
under 1%. The real test audio will be harder, so this gap is a lower bound.

Our end-to-end script reproduces the official baseline to the fourth digit (0.7382). The Task 2 `gold_style_v1`
instruction helps Omni only a little (+0.0051 BERTScore) and lowers BLEU (7.27 vs 10.18) and ROUGE-L (0.221 vs 0.252).
End-to-end stays 0.048 below the cascade, so the cascade is our Task 1 system (`notebooks/15_e2e.ipynb`).

On all 1000 dev items the cascade scores 0.7930, between the n=200 subset (0.7912) and devtest (0.7936), so the
200-item dev comparisons carry over to the full split (`notebooks/14_cascade_full_dev.ipynb`).

Perturbed audio hardly moves the answers: noise at 10 dB SNR more than doubles the WER (0.92% to 2.17%) and costs
0.0008 BERTScore; 10% faster speech costs 0.0002. Both are inside the noise of 200 items (±0.003). The VLM answers
well from slightly wrong transcripts, and names lost by Whisper ('ESSAOUIRA', 'Pointe') stay lost under every run
(`notebooks/13_asr_names_augment.ipynb`).

A Whisper names prompt (40 frequent capitalized words from train questions, `ct2` backend, dev n=200) lowers the WER
from 1.38% to 1.25% against the same backend without it (88% vs 89% exact transcripts) and recovers none of the 3 lost
names. All three are text written in the image ('ESSAOUIRA' on a boat, 'Royal Force', 'The Pointe'), so a general
list cannot hold them; a per-image prompt (text read from the image) would be the next try. Not run through the
cascade: the `ct2` backend runs on the CPU only.

### Submissions (`devtest`, scored on EvalAI)

| Run | n | BERTScore F1 | BLEU | ROUGE-L | Note |
|---|---:|---:|---:|---:|---|
| Cascade: turbo + Qwen3-VL-4B, `gold_style_v1` | 1000 | 0.7936 | 15.95 | 0.329 | first Task 1 submission; devtest WER 0.80%; Task 2 text twin 0.7947 (-0.0011) |
| Cascade: turbo + Qwen3-VL-4B + LoRA `lora_rag_r16_n4000`, `rag_v1` (final) | 1000 | **0.8582** | 31.72 | 0.513 | final Task 1 system: +0.0646 over the first submission; Task 2 text twin 0.8594 (-0.0012) |

Run on Kaggle with `scripts/run_asr.py` and `scripts/run_cascade.py` (`--split devtest --n 0`); result copied into
`results/t1_speech_cascade/` by hand. As on dev, speech costs almost nothing against the text question (-0.0011 here,
-0.0002 on dev).

The final system loses as little to speech on devtest: 0.8582 against 0.8594 for the same system with the text question
(-0.0012; dev -0.0015). Speech costs about 0.001 for both the plain and the fine-tuned VLM.

## Next

- LoRA fine-tuning on train
- Our own recordings for Task 1 (real speech instead of TTS)
