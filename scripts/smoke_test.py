import argparse
from dataclasses import dataclass

import dllm
import torch

from src.methods.fixed import fill


@dataclass
class SmokeTestConfig:
    model: str = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    prefix: str = "Tom was hungry after work, so he"
    suffix: str = " and ate all of it."
    length: int = 6


def parse_args() -> SmokeTestConfig:
    d = SmokeTestConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=d.model)
    parser.add_argument("--prefix", default=d.prefix)
    parser.add_argument("--suffix", default=d.suffix)
    parser.add_argument("--length", type=int, default=d.length)
    return SmokeTestConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    tokenizer = dllm.utils.get_tokenizer(model_name_or_path=cfg.model)
    model = dllm.utils.get_model(model_name_or_path=cfg.model).to("cuda").eval()
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    result = fill(model, tokenizer, encode(cfg.prefix), encode(cfg.suffix), cfg.length)
    print(f"device: {torch.cuda.get_device_name()}")
    print(cfg.prefix + "[" + tokenizer.decode(result["middle_ids"]) + "]" + cfg.suffix)


if __name__ == "__main__":
    main()
