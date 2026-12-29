import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from src.dreamon.dataset import load_expand_id


@dataclass
class DreamOnConfig:
    ckpt: Path | None = None
    model: str = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    prefix: str = "Tom was hungry after work, so he"
    suffix: str = " and ate all of it."
    init_len: int = 3
    max_len: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    expand_bias: float = 0.0
    delete_bias: float = 0.0
    trace: bool = False
    seed: int = 42


def sample_token(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    if temperature == 0:
        return int(logits.argmax())
    probs, tokens = (logits / temperature).softmax(-1).sort(descending=True)
    probs[probs.cumsum(-1) - probs >= top_p] = 0
    return int(tokens[torch.multinomial(probs, 1)])


def format_gap(gap: list[int], tokenizer, names: dict[int, str]) -> str:
    return " ".join(f"[{names.get(i) or tokenizer.decode([i]).strip()}]" for i in gap)


@torch.no_grad()
def fill(
    model,
    tokenizer,
    prefix_ids: list[int],
    suffix_ids: list[int],
    init_len: int,
    *,
    max_len: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    expand_id: int | None = None,
    expand_bias: float = 0.0,
    delete_bias: float = 0.0,
    trace: bool = False,
) -> dict:
    if init_len < 1 or max_len < 1:
        raise ValueError("init_len and max_len must be at least 1")
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("temperature must be >= 0 and top_p in (0, 1]")
    mask_id, eos_id = tokenizer.mask_token_id, tokenizer.eos_token_id
    if expand_id is None:
        expand_id = load_expand_id(tokenizer)
    names = {mask_id: "M", expand_id: "exp", eos_id: "del"}

    prefix_ids, suffix_ids = list(prefix_ids), list(suffix_ids)
    gap = [mask_id] * init_len
    expansions_left = max_len
    n_forward = 0
    if trace:
        print(f"{0:>4}  {format_gap(gap, tokenizer, names)}  {init_len}")

    while mask_id in gap:
        masked = [i for i, token in enumerate(gap) if token == mask_id]
        positions = torch.tensor(masked, device=model.device) + len(prefix_ids)
        canvas = torch.tensor([prefix_ids + gap + suffix_ids], device=model.device)
        logits = model(input_ids=canvas, logits_to_keep=positions).logits[0].float()
        n_forward += 1
        logits[:, mask_id] = -torch.inf
        logits[:, expand_id] += expand_bias
        logits[:, eos_id] += delete_bias
        if len(gap) >= max_len or expansions_left == 0:
            logits[:, expand_id] = -torch.inf

        best = int(logits.softmax(-1).amax(-1).argmax())
        position = masked[best]
        token = sample_token(logits[best], temperature, top_p)
        before, after = gap[:position], gap[position + 1 :]
        committed = before + [token] + after
        if token == expand_id:
            gap = before + [mask_id, mask_id] + after
            expansions_left -= 1
            edit = "expand"
        elif token == eos_id:
            gap = before + [i for i in after if i != mask_id]
            edit = "delete"
        else:
            gap = committed
            edit = "-"
        if trace:
            size = f"{len(committed)}"
            if len(gap) != len(committed):
                size += f"->{len(gap)}"
            row = format_gap(committed, tokenizer, names)
            print(f"{n_forward:>4}  {row}  {size}  {edit}")

    return {"middle_ids": gap, "n_forward": n_forward, "final_len": len(gap)}


def parse_args() -> DreamOnConfig:
    d = DreamOnConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=d.ckpt)
    parser.add_argument("--model", default=d.model)
    parser.add_argument("--prefix", default=d.prefix)
    parser.add_argument("--suffix", default=d.suffix)
    parser.add_argument("--init_len", type=int, default=d.init_len)
    parser.add_argument("--max_len", type=int, default=d.max_len)
    parser.add_argument("--temperature", type=float, default=d.temperature)
    parser.add_argument("--top_p", type=float, default=d.top_p)
    parser.add_argument("--expand_bias", type=float, default=d.expand_bias)
    parser.add_argument("--delete_bias", type=float, default=d.delete_bias)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--seed", type=int, default=d.seed)
    return DreamOnConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()

    import dllm
    import peft
    import transformers

    transformers.set_seed(cfg.seed)
    tokenizer = dllm.utils.get_tokenizer(model_name_or_path=cfg.model)
    model = dllm.utils.get_model(model_name_or_path=cfg.model)
    if cfg.ckpt is not None:
        model = peft.PeftModel.from_pretrained(model, str(cfg.ckpt))
    result = fill(
        model.eval(),
        tokenizer,
        tokenizer.encode(cfg.prefix, add_special_tokens=False),
        tokenizer.encode(cfg.suffix, add_special_tokens=False),
        cfg.init_len,
        max_len=cfg.max_len,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        expand_bias=cfg.expand_bias,
        delete_bias=cfg.delete_bias,
        trace=cfg.trace,
    )
    print(cfg.prefix + tokenizer.decode(result["middle_ids"]) + cfg.suffix)
    print(f"final_len={result['final_len']} n_forward={result['n_forward']}")


if __name__ == "__main__":
    main()
