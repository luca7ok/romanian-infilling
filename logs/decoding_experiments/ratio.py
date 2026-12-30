import json, sys
from transformers import AutoTokenizer
from src.dreamon.dataset import DreamOnDataset, NoiseConfig, load_expand_id
tok = AutoTokenizer.from_pretrained("dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1")
e = load_expand_id(tok)
rows = [json.loads(l) for _, l in zip(range(400), open("data/processed/rowiki/train.jsonl"))]
for name, cfg in [(n, NoiseConfig(**c)) for n, c in json.loads(sys.argv[1]).items()]:
    ds = DreamOnDataset(rows * 5, tok, e, cfg, seed=0)
    buckets = {"<0.3": 0, "0.3-0.5": 0, "0.5-0.8": 0, "0.8-1.2": 0, "1.2-2": 0, ">2": 0}
    full = 0
    for i in range(len(ds)):
        it = ds[i]
        r = rows[i % len(rows)]
        lp = len(tok.encode(r["prefix"], add_special_tokens=False)); ls = len(tok.encode(r["suffix"], add_special_tokens=False))
        L = len(tok.encode(r["middle"], add_special_tokens=False))
        gap = it["input_ids"][lp:len(it["input_ids"]) - ls]
        if (gap == tok.mask_token_id).float().mean() < 0.9:
            continue
        full += 1
        x = len(gap) / L
        k = "<0.3" if x < .3 else "0.3-0.5" if x < .5 else "0.5-0.8" if x < .8 else "0.8-1.2" if x < 1.2 else "1.2-2" if x < 2 else ">2"
        buckets[k] += 1
    print(name, "mostly-masked samples:", full, {k: round(v / full, 3) for k, v in buckets.items()})
