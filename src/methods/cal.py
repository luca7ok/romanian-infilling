# Adapted from NiuHechang/Calibrated_Adaptive_Length (Apache-2.0),
# itself adapted from ML-GSAI/LLaDA sampling code (MIT, Copyright (c) 2025 NieShenRuc).
# Changes: removed LLaDA hard-coded token IDs, added dLLM/fixed.fill integration.
from collections.abc import Callable
from functools import lru_cache
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from src.methods import fixed

DEFAULT_BIAS = (1.00, 1.77, 0.56, 0.06, 0.24)


def bias_value(length: int, params: tuple[float, float, float, float, float]) -> float:
    a, b, c, d, e = params
    return a * math.exp(-b * length) + c * math.exp(-d * length) + e


@lru_cache(maxsize=16)
def load_bias_params(path: str) -> tuple[float, float, float, float, float]:
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    params = payload.get("double_exp", payload)
    return tuple(float(params[k]) for k in ("a", "b", "c", "d", "e"))


@torch.no_grad()
def probe_confidence(
    model,
    mask_id: int,
    prefix_ids: list[int],
    suffix_ids: list[int],
    length: int,
) -> float:
    canvas = torch.tensor(
        [prefix_ids + [mask_id] * length + suffix_ids],
        dtype=torch.long,
        device=model.device,
    )
    logits = model(canvas, attention_mask=torch.ones_like(canvas)).logits
    gap_logits = logits[0, len(prefix_ids) : len(prefix_ids) + length].float()
    return float(F.softmax(gap_logits, dim=-1).amax(dim=-1).mean().item())


def search_length(
    score_fn: Callable[[int], float],
    init_len: int,
    max_len: int,
    dstep: int = 2,
    span: int = 1,
) -> tuple[int, int]:
    best_len = init_len
    best_score = score_fn(init_len)
    n_probes = 1
    for direction in (1, -1):
        curr = init_len + direction * span
        stale = 0
        while 1 <= curr <= max_len and stale < dstep:
            score = score_fn(curr)
            n_probes += 1
            if score > best_score:
                best_score, best_len = score, curr
                stale = 0
            else:
                stale += 1
            curr += direction * span
    return best_len, n_probes


@torch.no_grad()
def fill(
    model,
    tokenizer,
    prefix_ids: list[int],
    suffix_ids: list[int],
    init_len: int,
    *,
    bias: str | Path | None = None,
    bias_params: tuple[float, float, float, float, float] | None = None,
    max_len: int = 64,
    dstep: int = 2,
    span: int = 1,
) -> dict:
    if init_len < 1 or max_len < 1 or span < 1 or dstep < 0:
        raise ValueError("init_len, max_len, span must be >= 1 and dstep >= 0")
    params = (
        tuple(float(x) for x in bias_params)
        if bias_params is not None
        else (load_bias_params(str(bias)) if bias is not None else DEFAULT_BIAS)
    )
    mask_id = tokenizer.mask_token_id
    score_fn = lambda length: (
        probe_confidence(model, mask_id, prefix_ids, suffix_ids, length)
        / bias_value(length, params)
    )
    best_len, n_probes = search_length(score_fn, init_len, max_len, dstep=dstep, span=span)
    decoded = fixed.fill(model, tokenizer, prefix_ids, suffix_ids, best_len)
    return {
        "middle_ids": decoded["middle_ids"],
        "n_forward": n_probes + decoded["n_forward"],
        "final_len": decoded["final_len"],
    }
