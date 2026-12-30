from dllm.core.samplers import MDLMSampler, MDLMSamplerConfig


def fill_batch(
    model,
    tokenizer,
    prefixes: list[list[int]],
    suffixes: list[list[int]],
    init_lens: list[int],
) -> list[dict]:
    if min(init_lens) < 1:
        raise ValueError("init_len must be at least 1")
    mask_id = tokenizer.mask_token_id
    canvases = [p + [mask_id] * n + s for p, n, s in zip(prefixes, init_lens, suffixes)]
    config = MDLMSamplerConfig(
        steps=max(init_lens),
        block_size=max(map(len, canvases)),
        temperature=0.0,
        remasking="low_confidence",
        suppress_tokens=[mask_id],
    )
    output = MDLMSampler(model=model, tokenizer=tokenizer).infill(canvases, config)
    special = set(tokenizer.all_special_ids)
    results = []
    for row, prefix, n in zip(output.tolist(), prefixes, init_lens):
        middle = [token for token in row[len(prefix) : len(prefix) + n] if token not in special]
        results.append({"middle_ids": middle, "n_forward": n, "final_len": len(middle)})
    return results


def fill(model, tokenizer, prefix_ids: list[int], suffix_ids: list[int], init_len: int) -> dict:
    return fill_batch(model, tokenizer, [prefix_ids], [suffix_ids], [init_len])[0]
