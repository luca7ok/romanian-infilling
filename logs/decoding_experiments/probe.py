import json

import dllm
import peft
import torch

from src.dreamon.dataset import load_expand_id

name = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
tok = dllm.utils.get_tokenizer(model_name_or_path=name)
model = dllm.utils.get_model(model_name_or_path=name)
model = peft.PeftModel.from_pretrained(model, "checkpoints/dreamon_rowiki_d16/checkpoint-final").merge_and_unload().eval().to("cuda")
exp = load_expand_id(tok)
rows = [json.loads(l) for _, l in zip(range(3), open("data/processed/rowiki/dev.jsonl"))]
for r in rows:
    p = tok.encode(r["prefix"], add_special_tokens=False)
    s = tok.encode(r["suffix"], add_special_tokens=False)
    L = len(tok.encode(r["middle"], add_special_tokens=False))
    for n in (8, L, 64):
        x = torch.tensor([p + [tok.mask_token_id] * n + s], device="cuda")
        with torch.no_grad():
            lg = model(input_ids=x).logits[0, len(p):len(p) + n].float()
        lg[:, tok.mask_token_id] = -torch.inf
        pr = lg.softmax(-1)
        conf, top = pr.max(-1)
        ent = -(pr * pr.clamp_min(1e-12).log()).sum(-1)
        cells = []
        for i in range(n):
            t = int(top[i])
            w = "DEL" if t == tok.eos_token_id else "EXP" if t == exp else tok.decode([t]).strip()[:6]
            cells.append(f"{w}:{conf[i]:.2f}")
        print(f"L*={L} n={n} pdel={pr[:, tok.eos_token_id].mean():.2f} pexp={pr[:, exp].mean():.2f} argmax_prob={int(conf.argmax())} argmin_ent={int(ent.argmin())}")
        print("  " + " ".join(cells[:12]) + (" ... " + " ".join(cells[-4:]) if n > 12 else ""))
