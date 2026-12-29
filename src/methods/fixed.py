from dllm.core.samplers import MDLMSampler, MDLMSamplerConfig


def fill(
    model,
    tokenizer,
    prefix_ids: list[int],
    suffix_ids: list[int],
    init_len: int,
    temperature: float = 0.0,
) -> dict:
    if init_len < 1:
        raise ValueError("init_len must be at least 1")
    mask_id = tokenizer.mask_token_id
    canvas = prefix_ids + [mask_id] * init_len + suffix_ids
    config = MDLMSamplerConfig(
        steps=init_len,
        block_size=len(canvas),
        temperature=temperature,
        remasking="low_confidence",
        suppress_tokens=[mask_id],
    )
    output = MDLMSampler(model=model, tokenizer=tokenizer).infill([canvas], config)
    gap = output[0, len(prefix_ids) : len(prefix_ids) + init_len].tolist()
    special = set(tokenizer.all_special_ids)
    middle = [token for token in gap if token not in special]
    return {"middle_ids": middle, "n_forward": init_len, "final_len": len(middle)}
