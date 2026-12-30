import json
import sys
import time

import dllm
import peft
import torch

from src.dreamon.dataset import load_expand_id
from src.eval import bleu2, rouge_l, words


def fill_variant(model, tok, prefix, suffix, init_len, select, expand_id, max_len=128, del_threshold=0.0, expand_bias=0.0, delete_bias=0.0, no_repeat=False):
    mask_id, eos_id = tok.mask_token_id, tok.eos_token_id
    gap = [mask_id] * init_len
    budget = max_len
    n_forward = 0
    while mask_id in gap and n_forward < 400:
        masked = [i for i, t in enumerate(gap) if t == mask_id]
        positions = torch.tensor(masked, device=model.device) + len(prefix)
        canvas = torch.tensor([prefix + gap + suffix], device=model.device)
        logits = model(input_ids=canvas, logits_to_keep=positions).logits[0].float()
        n_forward += 1
        logits[:, mask_id] = -torch.inf
        logits[:, expand_id] += expand_bias
        logits[:, eos_id] += delete_bias
        if len(gap) >= max_len or budget == 0:
            logits[:, expand_id] = -torch.inf
        if select in ("anchored", "l2r_anchored", "window4"):
            for row, i in enumerate(masked):
                if i == 0 or gap[i - 1] in (mask_id, expand_id):
                    logits[row, eos_id] = -torch.inf
        if no_repeat:
            special = {mask_id, expand_id, eos_id}
            pairs = {(a, b) for a, b in zip(gap, gap[1:]) if a not in special and b not in special}
            for row, i in enumerate(masked):
                left = gap[i - 1] if i > 0 else None
                right = gap[i + 1] if i + 1 < len(gap) else None
                banned = {t for t in (left, right) if t is not None and t not in special}
                banned |= {b for a, b in pairs if a == left}
                banned |= {a for a, b in pairs if b == right}
                if banned:
                    logits[row, list(banned)] = -torch.inf
        probs = logits.softmax(-1)
        if select in ("confidence", "anchored"):
            score = probs.amax(-1)
        elif select == "no_delete":
            score = probs.clone()
            score[:, eos_id] = 0
            score = score.amax(-1)
        elif select == "words_only":
            score = probs.clone()
            score[:, eos_id] = 0
            score[:, expand_id] = 0
            score = score.amax(-1)
        elif select == "l2r_anchored":
            score = -torch.arange(len(masked), dtype=torch.float, device=probs.device)
        elif select == "window4":
            score = probs.amax(-1).clone()
            score[4:] = -1.0
        elif select == "left_to_right":
            score = -torch.arange(len(masked), dtype=torch.float, device=probs.device)
        else:
            raise ValueError(select)
        best = int(score.argmax())
        position = masked[best]
        p = probs[best].clone()
        if del_threshold > 0 and p[eos_id] < del_threshold:
            p[eos_id] = 0
        token = int(p.argmax())
        before, after = gap[:position], gap[position + 1 :]
        if token == expand_id:
            gap = before + [mask_id, mask_id] + after
            budget -= 1
        elif token == eos_id:
            gap = before + [i for i in after if i != mask_id]
        else:
            gap = before + [token] + after
    gap = [t for t in gap if t != mask_id]
    return gap, n_forward


def main():
    ckpt, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    settings = [s.split(":") for s in sys.argv[4].split(",")]
    name = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    tok = dllm.utils.get_tokenizer(model_name_or_path=name)
    model = dllm.utils.get_model(model_name_or_path=name)
    model = peft.PeftModel.from_pretrained(model, ckpt).merge_and_unload().eval().to("cuda")
    expand_id = load_expand_id(tok)
    rows = [json.loads(l) for _, l in zip(range(n), open(f"data/processed/{sys.argv[5] if len(sys.argv) > 5 else 'rowiki'}/dev.jsonl"))]
    with open(out, "a") as f:
        for select, init, thr, ml, eb, *rest in settings:
            init, thr, ml, eb = int(init), float(thr), int(ml), float(eb)
            db = float(rest[0]) if rest else 0.0
            nr = len(rest) > 1 and rest[1] == '1'
            t0 = time.time()
            st = []
            for r in rows:
                p = tok.encode(r["prefix"], add_special_tokens=False)
                s = tok.encode(r["suffix"], add_special_tokens=False)
                true_len = len(tok.encode(r["middle"], add_special_tokens=False))
                with torch.no_grad():
                    gap, nf = fill_variant(model, tok, p, s, init, select, expand_id, max_len=ml, del_threshold=thr, expand_bias=eb, delete_bias=db, no_repeat=nr)
                pred = tok.decode(gap)
                ref_w, pred_w = words(r["middle"]), words(pred)
                st.append((bleu2(ref_w, pred_w), rouge_l(ref_w, pred_w), len(gap), true_len, nf))
                f.write(json.dumps({"ckpt": ckpt, "select": select, "init": init, "thr": thr, "max_len": ml, "expand_bias": eb, "delete_bias": db, "no_repeat": nr, "id": r["id"], "ref": r["middle"], "pred": pred, "final_len": len(gap), "true_len": true_len}, ensure_ascii=False) + "\n")
            k = len(st)
            print(json.dumps(dict(
                ckpt=ckpt.split("/")[1], select=select, init=init, thr=thr, max_len=ml, expand_bias=eb, delete_bias=db, no_repeat=nr,
                bleu2=round(sum(x[0] for x in st) / k, 4),
                rougeL=round(sum(x[1] for x in st) / k, 4),
                len_err=round(sum(abs(x[2] - x[3]) for x in st) / k, 1),
                exact=sum(x[2] == x[3] for x in st),
                empty=sum(x[2] == 0 for x in st),
                median_final=sorted(x[2] for x in st)[k // 2],
                median_true=sorted(x[3] for x in st)[k // 2],
                fwd=round(sum(x[4] for x in st) / k, 1),
                sec=round(time.time() - t0),
            )), flush=True)


if __name__ == "__main__":
    main()
