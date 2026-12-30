# Romanian text infilling with diffusion LMs: project context

Read this before any task. The full method descriptions are in `docs/nlp_theoretical_report.pdf`
(DreamOn: Section V, CAL: Section VI) and the plan is in `docs/Romanian_Infilling_Plan.pdf`.
The task list is in `PLAN.md`. Do one task at a time.

## Goal
Fill a hidden middle span M between a prefix P and a suffix S with a masked diffusion LM,
when the length of M is unknown. Compare four ways of handling the length:
- **fixed**: canvas of L masks, L given (several values)
- **oracle**: canvas of L* masks, L* = true length (upper bound)
- **CAL** (owner: Matei): training-free; search L before decoding with calibrated first-step confidence
- **DreamOn** (owner: Luca): fine-tune with `[expand]` / `[delete]` so the gap grows or shrinks while decoding

## Model and toolkit
- Model: `dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1`, loaded with the dLLM toolkit (`third_party/dllm`).
- Mask token: always `tokenizer.mask_token_id`. Never hard-code token IDs.
- No logit shift: `logits[:, i]` predicts token i (`right_shift_logits=False`).
- Fixed-length infilling: `dllm.core.samplers.MDLMSampler.infill()` fills mask tokens in place.
- Training: `dllm.core.trainers.MDLMTrainer` masks only positions where `labels != -100`.
- LoRA for all fine-tuning (plan, step 3). Full fine-tuning only as a fallback for DreamOn.

## Datasets (do not change; they come from the plan)
| name | source | gap | splits |
|---|---|---|---|
| `roc` (English, main) | ROCStories (request access from the official site) | middle sentence | as in the English part of the project |
| `rowiki` (Romanian, main) | Hugging Face `wikimedia/wikipedia`, Romanian config | one middle sentence of a 3 to 6 sentence paragraph | 50k / 2k / 2k |
| `laroseda` (Romanian, extra) | `https://github.com/ancatache/LaRoSeDa`, `data_splitted/laroseda_{train,test}.json` (fields: index, title, content, starRating) | 1 to 12 consecutive words | 12k / 3k (existing split) |
| `grammar` | `data/grammar/ro_grammar.jsonl`, about 50 hand-written examples | depends on the example | test only |

Cleaning (Romanian): map cedilla forms to comma-below (ş→ș, Ş→Ș, ţ→ț, Ţ→Ț); drop very short texts.

## Data format (shared by every script)
`data/processed/{dataset}/{split}.jsonl`, one example per line:
```json
{"id": "rowiki-000123", "prefix": "...", "middle": " ...", "suffix": " ..."}
```
- Keep the leading space on `middle` and `suffix` so that prefix + middle + suffix is the original text.
- Tokenize the three pieces **separately** with `add_special_tokens=False`, the same way in training and testing.
  L* = number of tokens in `middle`.
- Max sequence length: about 192 tokens (256 for DreamOn training, because of appended deletions).

## The shared interface
Every method implements, in `src/methods/`:
```python
def fill(model, tokenizer, prefix_ids, suffix_ids, init_len, **cfg) -> dict:
    # returns {"middle_ids": list[int], "n_forward": int, "final_len": int}
```
`src/run.py --method {fixed,oracle,cal,dreamon} --dataset ... --init_len ... --ckpt ...` runs one setting and writes
`results/{dataset}/{method}/{ckpt_name}_L{init_len}.jsonl` (one line per example: id, reference, prediction,
true_len, final_len, n_forward) plus a `.summary.json` produced by `src/eval.py`.

## Evaluation (from the plan)
- **BLEU-2** (report Eq. 3) and **ROUGE-L** (Eq. 4), sentence level, averaged over examples, computed on **words**
  (lowercase, split on whitespace and punctuation, keep diacritics). Implement both directly.
  Do NOT use the default `rouge_score` tokenizer: it removes every non-ASCII character, including Romanian diacritics.
- **Length error** |final_len − L*| and **exact-length rate** (final_len == L*), in **tokens**.
- `--strip_diacritics` option: remove diacritics from prediction and reference before scoring.
- Grammar set and human evaluation (1 to 3 scale) are scored by hand; see `PLAN.md` tasks 7 and 8.

## Known pitfalls (check these in every review)
- DreamOn's code hard-codes `expand_token_id = 151667`; in the Qwen3 tokenizer this is `<think>`. Pick our own token.
- In DreamOn's code `[delete]` is simply EOS: appended EOS tokens are always masked and their target is EOS.
- CAL's code hard-codes LLaDA IDs (126336 mask, 126081, 126348). Remove them.
- CAL's text script decodes with the initial length by default. Our CAL must decode with the selected length.
- dLLM's SFT example pads labels with the pad token (trains on padding). Use `label_pad_token_id=-100`.
- The CAL bias B(L) is fitted separately per language (English, Romanian).

## Conventions
- Python 3.10+, type hints, one config dataclass per script, `argparse` or `HfArgumentParser`.
- Seed everything (`--seed`, default 42). Log the git commit hash in every results file.
- Small unit tests in `tests/` for data prep, metrics, the CAL search and the DreamOn edit rule (run on CPU).
- Do not modify files in `third_party/`. Copy code from there into `src/` and keep the license header.
- Do not commit data or checkpoints. Commit results and logs, but never anything with ROCStories text.
