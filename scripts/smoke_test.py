import argparse
from dataclasses import dataclass

import torch
import transformers

import dllm
from dllm.core.samplers import MDLMSampler, MDLMSamplerConfig


@dataclass
class SmokeTestConfig:
    model: str = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    prefix: str = "Tom was hungry after work, so he"
    suffix: str = " and ate all of it."
    length: int = 6
    seed: int = 42


def parse_args() -> SmokeTestConfig:
    defaults = SmokeTestConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=defaults.model)
    parser.add_argument("--prefix", default=defaults.prefix)
    parser.add_argument("--suffix", default=defaults.suffix)
    parser.add_argument("--length", type=int, default=defaults.length)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    return SmokeTestConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    if cfg.length < 1:
        raise SystemExit("--length must be at least 1")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    transformers.set_seed(cfg.seed)

    model = dllm.utils.get_model(model_name_or_path=cfg.model).eval()
    tokenizer = dllm.utils.get_tokenizer(model_name_or_path=cfg.model)
    mask_id = tokenizer.mask_token_id

    prefix_ids = tokenizer.encode(cfg.prefix, add_special_tokens=False)
    suffix_ids = tokenizer.encode(cfg.suffix, add_special_tokens=False)
    canvas = prefix_ids + [mask_id] * cfg.length + suffix_ids

    sampler = MDLMSampler(model=model, tokenizer=tokenizer)
    sampler_config = MDLMSamplerConfig(
        steps=cfg.length, block_size=len(canvas), temperature=0.0
    )
    output = sampler.infill([canvas], sampler_config)[0].tolist()

    start, end = len(prefix_ids), len(prefix_ids) + cfg.length
    middle_ids = output[start:end]
    if output[:start] != prefix_ids or output[end:] != suffix_ids:
        raise SystemExit("infill() changed the prefix or suffix")
    if mask_id in middle_ids:
        raise SystemExit("infill() left masks unfilled")

    print(f"device:        {model.device} ({torch.cuda.get_device_name(model.device)})")
    print(f"model class:   {type(model).__name__}")
    print(f"mask token:    {tokenizer.mask_token} (id {mask_id})")
    print(f"canvas:        {tokenizer.decode(canvas)}")
    print(f"middle ids:    {middle_ids}")
    print(f"middle:        {tokenizer.decode(middle_ids)!r}")
    print(f"result:        {tokenizer.decode(output)}")


if __name__ == "__main__":
    main()
