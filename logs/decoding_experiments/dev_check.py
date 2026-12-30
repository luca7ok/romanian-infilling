import json
import sys
import time

import dllm
import peft
import torch

from src.eval import bleu2, rouge_l, words
from src.methods.dreamon import fill

ckpt, n = sys.argv[1], int(sys.argv[2])
inits = [int(x) for x in sys.argv[3].split(",")]
out = sys.argv[4]
model_name = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
torch.manual_seed(42)
tok = dllm.utils.get_tokenizer(model_name_or_path=model_name)
model = dllm.utils.get_model(model_name_or_path=model_name)
model = peft.PeftModel.from_pretrained(model, ckpt).merge_and_unload().eval().to("cuda")
rows = [json.loads(l) for _, l in zip(range(n), open("data/processed/rowiki/dev.jsonl"))]
res = {}
with open(out, "w") as f:
    for L in inits:
        t0 = time.time()
        stats = []
        for r in rows:
            p = tok.encode(r["prefix"], add_special_tokens=False)
            s = tok.encode(r["suffix"], add_special_tokens=False)
            true_len = len(tok.encode(r["middle"], add_special_tokens=False))
            with torch.no_grad():
                o = fill(model, tok, p, s, L)
            pred = tok.decode(o["middle_ids"])
            stats.append((bleu2(words(r["middle"]), words(pred)), rouge_l(words(r["middle"]), words(pred)), o["final_len"], true_len, o["n_forward"]))
            f.write(json.dumps({"init": L, "id": r["id"], "ref": r["middle"], "pred": pred, "final_len": o["final_len"], "true_len": true_len}, ensure_ascii=False) + "\n")
        k = len(stats)
        fl = sorted(x[2] for x in stats)
        res[L] = dict(
            bleu2=round(sum(x[0] for x in stats) / k, 4),
            rougeL=round(sum(x[1] for x in stats) / k, 4),
            len_err=round(sum(abs(x[2] - x[3]) for x in stats) / k, 1),
            exact=sum(x[2] == x[3] for x in stats),
            empty=sum(x[2] == 0 for x in stats),
            median_final=fl[k // 2],
            median_true=sorted(x[3] for x in stats)[k // 2],
            fwd=round(sum(x[4] for x in stats) / k, 1),
            sec=round(time.time() - t0),
        )
        print(L, res[L], flush=True)
