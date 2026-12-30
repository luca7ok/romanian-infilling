import json
import sys
import time

import dllm
import peft
import torch

from src.eval import bleu2, rouge_l, words
from src.methods.dreamon import fill

ckpt, dataset, n, init = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
samples, temperature = int(sys.argv[5]), float(sys.argv[6])
max_len = int(sys.argv[7]) if len(sys.argv) > 7 else 64
name = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
torch.manual_seed(42)
tok = dllm.utils.get_tokenizer(model_name_or_path=name)
model = dllm.utils.get_model(model_name_or_path=name)
model = peft.PeftModel.from_pretrained(model, ckpt).merge_and_unload().eval().to("cuda")
rows = [json.loads(l) for _, l in zip(range(n), open(f"data/processed/{dataset}/dev.jsonl"))]


def pick(cands: list[list[str]]) -> int:
    best, best_score = 0, -1.0
    for i, a in enumerate(cands):
        score = sum(rouge_l(b, a) for j, b in enumerate(cands) if j != i)
        if score > best_score:
            best, best_score = i, score
    return best


t0 = time.time()
greedy, chosen = [], []
for r in rows:
    p = tok.encode(r["prefix"], add_special_tokens=False)
    s = tok.encode(r["suffix"], add_special_tokens=False)
    true_len = len(tok.encode(r["middle"], add_special_tokens=False))
    outs = []
    with torch.no_grad():
        outs.append(fill(model, tok, p, s, init, max_len=max_len))
        for _ in range(samples):
            outs.append(fill(model, tok, p, s, init, max_len=max_len, temperature=temperature, top_p=0.9))
    texts = [tok.decode(o["middle_ids"]) for o in outs]
    cand_words = [words(t) for t in texts]
    k = pick(cand_words)
    ref = words(r["middle"])
    for store, i in ((greedy, 0), (chosen, k)):
        store.append((bleu2(ref, cand_words[i]), rouge_l(ref, cand_words[i]), abs(outs[i]["final_len"] - true_len)))
for label, st in (("greedy", greedy), (f"best_of_{samples + 1}", chosen)):
    m = len(st)
    print(json.dumps(dict(ckpt=ckpt.split("/")[1], dataset=dataset, init=init, pick=label, temperature=temperature,
                          bleu2=round(sum(x[0] for x in st) / m, 4), rougeL=round(sum(x[1] for x in st) / m, 4),
                          len_err=round(sum(x[2] for x in st) / m, 1), sec=round(time.time() - t0))), flush=True)
