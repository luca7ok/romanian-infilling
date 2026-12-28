# Task plan for Claude Code

Each task has an owner, a prompt to paste into Claude Code, and a "done when" check.
Work through them in order; tasks 5a and 5b run in parallel.

How to work:
- Start each task in a fresh Claude Code session, in plan mode (Shift+Tab), so it shows you the plan before writing code.
- Paste the prompt, read the plan, correct it, then let it write the code.
- Run the "done when" check yourself, then commit (`git commit`) before the next task.
- If a result looks wrong, ask Claude Code to explain it before asking it to fix it.

---

## Task 0: Repository setup (both, week 1)

Do this by hand first:
```bash
mkdir romanian-infilling && cd romanian-infilling && git init
mkdir -p docs third_party data src tests results
# copy the two PDFs into docs/ and CLAUDE.md + PLAN.md into the root
git clone https://github.com/ZHZisZZ/dllm third_party/dllm
git clone https://github.com/DreamLM/DreamOn third_party/DreamOn
git clone https://github.com/NiuHechang/Calibrated_Adaptive_Length third_party/CAL
```

Prompt:
> Read CLAUDE.md. Set up the Python environment: install third_party/dllm in editable mode plus peft, datasets,
> scipy and pytest, and write requirements.txt. Add a .gitignore for data/, results/, checkpoints and third_party/.
> Then write scripts/smoke_test.py: load dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1 on the GPU, build
> prefix + [mask]*L + suffix for "Tom was hungry after work, so he" / " and ate all of it." with L = 6,
> fill it with MDLMSampler.infill(), and print the result and the mask token id.

Done when: the smoke test prints a filled sentence and `torch.cuda.is_available()` is True.

---

## Task 1: Data preparation (both, week 1)

Prompt:
> Read CLAUDE.md, sections Datasets and Data format. Write src/data_prep.py with one function per dataset
> (roc, rowiki, laroseda), all writing the shared JSONL format.
> - rowiki: load the Romanian Wikipedia from Hugging Face, split articles into paragraphs, keep paragraphs of
>   3 to 6 sentences (use a sentence splitter that handles Romanian abbreviations), hide one middle sentence
>   (not the first or the last). Splits 50k / 2k / 2k, fixed seed.
> - laroseda: download the two JSON files from the GitHub repo in CLAUDE.md, use title + content, hide 1 to 12
>   consecutive words (not at the very start or end), keep the existing 12k / 3k split; take 2k of train as dev.
> - roc: hide the middle sentence of each story (if we already have English data prep, ask me for its path first).
> Normalize diacritics to comma-below forms and drop very short texts. Print statistics per split:
> count, and the distribution of L* in Qwen tokens (min, median, 95th and 99th percentile, max).
> Add tests in tests/test_data_prep.py: prefix + middle + suffix equals the cleaned original text,
> and no cedilla characters remain.

Done when: the three datasets exist under data/processed/, the tests pass, and you have written down the
99th percentile of L* for each dataset (you need it for Lmax in tasks 5a and 5b).

---

## Task 2: Evaluation (both, week 1)

Prompt:
> Read CLAUDE.md, section Evaluation, and Section I.B of docs/nlp_theoretical_report.pdf (Eqs. 3 and 4).
> Write src/eval.py: BLEU-2 and ROUGE-L implemented directly (word level, lowercase, keep diacritics),
> length error and exact-length rate in tokens, and a --strip_diacritics option. Input: a results JSONL as
> described in CLAUDE.md. Output: a .summary.json with the mean of every metric and the average n_forward.
> Add src/collect.py that gathers all summaries into one CSV (dataset, method, checkpoint, init_len, metrics).
> Add tests with hand-computed values, including a Romanian example with diacritics.

Done when: the tests pass and a Romanian sentence compared with itself scores 1.0 on both text metrics.

---

## Task 3: Fixed, oracle and zero-shot baseline (Matei, week 1)

Prompt:
> Read CLAUDE.md, section The shared interface. Write src/methods/fixed.py (canvas of init_len masks, decode with
> MDLMSampler.infill, low-confidence remasking, one token per step) and src/methods/oracle.py (same, with L*).
> Write src/run.py as described in CLAUDE.md, with batching where the canvas lengths match.
> Then run the zero-shot check on the base model: oracle on the dev split of roc, rowiki and laroseda.

Done when: results/*/oracle/base_* exist and the summaries look reasonable (read 20 outputs by hand).

---

## Task 4: Infilling fine-tuning (Matei, week 4)

Prompt:
> Read CLAUDE.md. Write src/train_sft.py based on third_party/dllm/examples/a2d/mdlm/sft.py and MDLMTrainer:
> input_ids = prefix + middle + suffix, labels = -100 on prefix and suffix, so that only the middle is masked.
> LoRA (r=32 default, all attention and MLP projections), learning rate 2e-4, bf16, max length 192,
> label_pad_token_id=-100, evaluation loss on the dev split, checkpoint at the end.
> Options: --dataset (one or several), --lora_r, --epochs. Leave a hook for a --dreamon flag that Luca will fill in
> (a different dataset class and compute_loss), but do not implement DreamOn.
> Optional, separate script src/train_adapt.py: light adaptation, plain MDLM training on raw rowiki paragraphs
> (any token can be masked), a few hours, using examples/a2d/mdlm/pt.py as the template.

Then run: fixed (all init lengths) and oracle on the fine-tuned checkpoints.

Done when: oracle on the fine-tuned model beats oracle on the base model on rowiki dev.

---

## Task 5a: CAL (Matei, week 4)

Prompt:
> Read CLAUDE.md and Section VI of docs/nlp_theoretical_report.pdf (Eqs. 19 to 21, Algorithm 3).
> Read third_party/CAL/llada_cal/llada_cal.py (get_conf_at_len and the search loop) and
> third_party/CAL/motivation/calibrate_llada.py (collect and fit).
> 1. src/cal/collect.py: for about 100 dev examples, compute Phi(L) (mean top-1 probability over the gap after one
>    forward pass on prefix + [mask]*L + suffix) for L = 1..Lmax. Save to JSONL.
> 2. src/cal/fit_bias.py: fit B(L) = a*exp(-bL) + c*exp(-dL) + e with scipy curve_fit, excluding lengths within
>    ±4 of each example's L*. Save to configs/bias_{lang}.json and plot raw Phi, B(L) and Phi/B for 5 examples.
> 3. src/methods/cal.py: bidirectional hill climbing from init_len with step 1 and tolerance D, then decode once
>    with the SELECTED length using the fixed-length decoder. Count every probe in n_forward.
> Copy the search code with its license header, replace hard-coded LLaDA IDs with tokenizer.mask_token_id.
> Tests on CPU: the search returns the peak of a hand-made Phi curve (use Table V of the report).

Settings: D = 2 for text. Initial lengths {8, 16, 32} for roc and rowiki, {2, 4, 8, 16} for laroseda.
Lmax = 99th percentile of L* from task 1. Fit one bias for English (roc) and one for Romanian (rowiki).

Done when: the CAL unit test passes and CAL beats fixed on rowiki dev for at least the smallest init length.

---

## Task 5b: DreamOn (Luca, week 4)

Prompt 1 (data and loss):
> Read CLAUDE.md and Section V of docs/nlp_theoretical_report.pdf (Eqs. 16 to 18, Fig. 7).
> Read third_party/DreamOn/src/trainer/sft_expand_dataset.py, especially masking_merge_for_response.
> 1. Pick the [expand] token: list the tokenizer's special tokens, choose one that is not the mask, EOS, pad,
>    <think> or </think> and is not used by our data; save the choice in configs/dreamon.json. If none is safe,
>    add a new token and resize the embeddings.
> 2. src/dreamon/dataset.py: for each example, append K ~ U{0..64} EOS tokens to the middle, with K capped so the
>    sequence fits max length 256. Mask middle tokens with ratio t ~ U(0,1); appended EOS are always masked.
>    Merge adjacent masks: the kept position gets target [expand], the second position is removed from the
>    sequence. Merge probability 0.5; dynamic inverse schedule, static schedule with probability 0.4 (as in their code).
>    Return input_ids, labels (-100 outside masked positions), t.
> 3. In src/train_sft.py, implement the --dreamon flag: use this dataset and a compute_loss that does NOT re-mask,
>    computes cross-entropy on masked positions times 1/t times the weights omega_n of Eq. 18.
>    Same LoRA settings as Matei's runs; if [expand] is never predicted on dev, add embed_tokens and lm_head to
>    modules_to_save.
> Tests on CPU: for the middle "cooked a big pot of pasta" the dataset produces valid targets, and the weights
> of all EOS targets sum to the weight of one ordinary token.

Prompt 2 (decoding):
> Read Algorithm 2 and Fig. 8 in docs/nlp_theoretical_report.pdf. Write src/methods/dreamon.py implementing fill():
> start from prefix + [mask]*init_len + suffix; at each step run the model, choose the most confident masked
> position in the gap, sample a token (temperature and top-p configurable); [expand] becomes two masks,
> EOS removes that position and every mask after it in the gap, any other token is written in place.
> When the gap reaches Lmax, forbid [expand]. Return middle_ids, n_forward and final_len.
> Add a --trace option that prints the gap after every step (like Fig. 8).
> Tests on CPU with a fake model that returns scripted predictions: the canvas grows from 3 to 6 and
> shrinks from 9 to 6.

Done when: the tests pass, and on rowiki dev DreamOn's score changes little across init lengths {8, 16, 32}.

---

## Task 6: Run all experiments (both, week 4 to 5)

Prompt:
> Write scripts/run_all.sh (or src/run_all.py) that runs every combination below on the test splits and then
> calls src/collect.py:
> - methods: fixed, oracle, cal, dreamon
> - datasets: roc, rowiki, laroseda
> - checkpoints: base (zero-shot), sft, sft+adaptation (if it exists), dreamon
> - init lengths: {8, 16, 32} for roc and rowiki, {2, 4, 8, 16} for laroseda
> Skip settings whose results file already exists. Then write src/plots.py: score versus initial length,
> one line per method, one panel per dataset.

The experiments in the plan, and what to compare:
| Comparison | Rows of the CSV |
|---|---|
| Zero-shot vs fine-tuned | oracle and fixed, base vs sft |
| With vs without light adaptation | sft vs sft+adaptation |
| Romanian vs English | CAL and DreamOn gains over fixed, rowiki vs roc |
| Wikipedia vs LaRoSeDa | same methods, rowiki vs laroseda, with and without --strip_diacritics |

---

## Task 7: Grammar test set (both, week 5)

By hand: write about 50 examples in data/grammar/ro_grammar.jsonl (shared format plus "phenomenon":
agreement, article, case, diacritics, and "accept": a list of acceptable middles or a short rule).

Prompt:
> Run every method and checkpoint on data/grammar/ro_grammar.jsonl and write results/grammar/sheet.csv with
> id, phenomenon, prefix, suffix, method, prediction, and an empty "correct" column for us to fill in.

---

## Task 8: Human evaluation (both, week 5)

Prompt:
> Write src/export_human_eval.py: take 50 to 100 random rowiki test ids, collect the prediction of every method
> for each id, shuffle, hide the method names, and write results/human/sheet.csv (item, prefix, prediction, suffix,
> rating_matei, rating_luca) plus a separate key file. Write src/score_human_eval.py that joins the ratings with
> the key and reports the mean rating per method and the agreement between the two raters.

---

## Task 9: Results for the report (both, week 5)

Prompt:
> From results/all.csv, the grammar sheet and the human evaluation, make the tables for the report:
> main table (methods x datasets, BLEU-2 / ROUGE-L / exact-length rate / average forward passes),
> the plot from task 6, grammar accuracy per phenomenon, and mean human rating per method.
> Output LaTeX tables in results/tables/.
