# Project status (30 December 2026)

## What happened

- Tasks 0 to 2 are done: setup, data for `roc`, `rowiki` and `laroseda`, and the metrics.
- Fixed and oracle (Task 3) and plain fine-tuning (Task 4) were written on Luca's side, so Matei does not need to.
- DreamOn (Task 5b) took several training attempts on rowiki. The models that were replaced are deleted; their logs are in `logs/training/`.
- On the night of 29 to 30 December we trained the three fine-tuned models (3.5 hours) and ran the test sets for 6 hours: all of rowiki, almost all of laroseda, and one roc setting. The run was stopped there because the PC was needed.
- The code was cleaned up: unused options and scripts removed, shared code merged, all tests pass.

## How it works now

**Model.** `dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1`, a masked diffusion model, loaded with the dLLM toolkit.

**Data.** `data/processed/{dataset}/{split}.jsonl`, one gap per line: `prefix`, `middle`, `suffix`.

| dataset | train | dev | test | gap |
|---|---|---|---|---|
| roc (English) | 48,663 | 2,000 | 2,000 | middle sentence of a story |
| rowiki | 50,000 | 2,000 | 2,000 | middle sentence of a paragraph |
| laroseda | 8,546 | 2,000 | 2,977 | 1 to 12 words of a review |

**Methods.** Each one is a `fill()` function in `src/methods/`.
- `fixed.py`: put L masks in the gap and fill them, one token per step, most confident first. Oracle is the same with L = the true length.
- `dreamon.py`: the model may also write `[expand]` (one mask becomes two) or `[delete]` (the mask is removed), so the gap can grow or shrink while it writes.
- `cal.py`: not written yet (Matei).

**Training.** `src/train_sft.py`, LoRA (rank 32) on every attention and MLP layer, learning rate 2e-4, batch 8.
- Plain fine-tuning: only the middle is masked and learned, prefix and suffix stay visible.
- DreamOn (`--dreamon`): the same, plus noise that merges masks (target `[expand]`) and appends extra masks (target `[delete]`).
- One model per dataset: rowiki 1 epoch, roc and laroseda 3 epochs.

**Running.**
- `scripts/train_all.sh` trains every model.
- `python -m src.run_all` runs every method, model and length on the test sets and writes `results/all.csv`. It skips anything already done.
- `python -m src.plots` draws the score against the starting length.
- Metrics (`src/eval.py`): BLEU-2 and ROUGE-L on words, length error and exact-length rate in tokens.

## Results (test sets)

Base = the model as downloaded, sft = fine-tuned. Each cell is ROUGE-L / BLEU-2, higher is better.

**rowiki** (true length: 38.7 tokens on average)

| | L = 8 | L = 16 | L = 32 | true length |
|---|---|---|---|---|
| fixed, base | 0.018 / 0.000 | 0.032 / 0.001 | 0.038 / 0.005 | 0.037 / 0.005 |
| fixed, sft | 0.100 / 0.007 | 0.127 / 0.020 | 0.135 / 0.033 | 0.140 / 0.038 |
| DreamOn | 0.029 / 0.004 | 0.080 / 0.013 | 0.125 / 0.027 | |

**laroseda** (true length: 10.2 tokens on average)

| | L = 2 | L = 4 | L = 8 | L = 16 | true length |
|---|---|---|---|---|---|
| fixed, base | 0.010 / 0.001 | 0.014 / 0.002 | 0.018 / 0.002 | 0.016 / 0.002 | 0.018 / 0.004 |
| fixed, sft | 0.120 / 0.038 | 0.152 / 0.036 | 0.153 / 0.033 | 0.128 / 0.027 | 0.208 / 0.100 |
| DreamOn | 0.105 / 0.034 | 0.108 / 0.036 | not run | not run | |

**roc** (true length: 10.1 tokens on average)

Only one setting has run: fixed, base, L = 8 gives 0.139 / 0.023.

What this shows:
- **Fine-tuning is what makes infilling work.** It gives about 4 times the base model's score on rowiki and 8 to 12 times on laroseda.
- **DreamOn does not control length on Romanian.** On rowiki its answer length follows the starting length (length error 36 / 28 / 17 tokens at L = 8 / 16 / 32) and at L = 8 it leaves 74% of the gaps empty. On laroseda its answers are 1.8 tokens on average against a true 10.2. It never beats plain fine-tuning there.
- **The base model is fine in English and bad in Romanian.** With no fine-tuning, fixed L = 8 scores 0.139 on roc and 0.018 on rowiki.
- Knowing the true length still helps a lot (laroseda 0.208 against 0.153), so a good length method has room to gain.

Plots: `results/plots/`. All numbers: `results/all.csv`. Results and logs are in git, except roc predictions (ROCStories text must not be posted).

**Still to run:** the rest of roc (10 settings, about 3.5 hours) and laroseda DreamOn L = 8 and 16 (about 2 hours). `python -m src.run_all --datasets roc laroseda` does both and skips what is done.

## What Matei has left

1. **CAL (Task 5a).** Write `src/cal/collect.py`, `src/cal/fit_bias.py` and `src/methods/cal.py` as in `PLAN.md`, with the CPU test.
   - `cal.py` must have the same `fill(model, tokenizer, prefix_ids, suffix_ids, init_len, **options)` as `src/methods/fixed.py`. It can call `fixed.fill` with the length it picks. Count every probe in `n_forward`.
   - Fit one bias for English (roc) and one for Romanian (rowiki). Put per-dataset options (bias file, Lmax) in `OPTIONS` in `src/run_all.py`.
   - Then `python -m src.run_all --methods cal` runs only the 20 CAL settings (base and sft, every length) and rebuilds `results/all.csv`.
2. **Together with Luca:** the grammar set (Task 7), the human evaluation (Task 8) and the report tables (Task 9).

Already done, nothing to do: fixed and oracle (Task 3), plain fine-tuning and its three models (Task 4).
Dropped: the optional light-adaptation model (`train_adapt.py`).
Changed: the laroseda test set is no longer filtered. It has 2,977 of the 3,000 official reviews; 23 are too short to hold a gap.
