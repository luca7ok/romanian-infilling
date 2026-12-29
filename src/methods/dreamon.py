import torch

from src.dreamon.dataset import load_expand_id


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
    expand_id: int | None = None,
    expand_bias: float = 0.0,
    trace: bool = False,
) -> dict:
    if init_len < 1 or max_len < 1:
        raise ValueError("init_len and max_len must be at least 1")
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
        if len(gap) >= max_len or expansions_left == 0:
            logits[:, expand_id] = -torch.inf

        best = int(logits.softmax(-1).amax(-1).argmax())
        position = masked[best]
        token = int(logits[best].argmax())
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
