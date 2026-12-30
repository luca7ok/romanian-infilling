import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

from src.eval import git_commit
from src.methods.cal import probe_confidence


@dataclass
class CollectConfig:
    dataset: str
    output: Path
    split: str = "dev"
    limit: int = 100
    max_len: int = 100
    ckpt: Path | None = None
    data_dir: Path = Path("data/processed")
    model: str = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    seed: int = 42


def parse_args() -> CollectConfig:
    d = CollectConfig(dataset="", output=Path())
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default=d.split)
    parser.add_argument("--limit", type=int, default=d.limit)
    parser.add_argument("--max_len", type=int, default=d.max_len)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--data_dir", type=Path, default=d.data_dir)
    parser.add_argument("--model", default=d.model)
    parser.add_argument("--seed", type=int, default=d.seed)
    return CollectConfig(**vars(parser.parse_args()))


def collect_phi(
    model,
    tokenizer,
    rows: list[dict[str, str]],
    max_len: int,
) -> list[dict]:
    mask_id = tokenizer.mask_token_id
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    records = []
    for row in rows:
        prefix_ids = encode(row["prefix"])
        suffix_ids = encode(row["suffix"])
        true_len = len(encode(row["middle"]))
        phi = {
            str(length): probe_confidence(model, mask_id, prefix_ids, suffix_ids, length)
            for length in range(1, max_len + 1)
        }
        records.append({"id": row["id"], "true_len": true_len, "phi": phi})
    return records


def main() -> None:
    cfg = parse_args()
    import dllm
    import torch
    import transformers

    transformers.set_seed(cfg.seed)
    tokenizer = dllm.utils.get_tokenizer(model_name_or_path=cfg.model)
    model = dllm.utils.get_model(model_name_or_path=cfg.model)
    if cfg.ckpt is not None:
        import peft

        model = peft.PeftModel.from_pretrained(model, str(cfg.ckpt)).merge_and_unload()
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device).eval()

    data_path = cfg.data_dir / cfg.dataset / f"{cfg.split}.jsonl"
    with open(data_path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()][: cfg.limit]

    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    start = time.time()
    ckpt_str = None if cfg.ckpt is None else str(cfg.ckpt)
    with open(cfg.output, "w", encoding="utf-8") as handle:
        for i, row in enumerate(rows, start=1):
            rec = collect_phi(model, tokenizer, [row], cfg.max_len)[0]
            rec |= {"max_len": cfg.max_len, "ckpt": ckpt_str, "git_commit": commit}
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            handle.flush()
            if i % 10 == 0 or i == len(rows):
                print(f"{i}/{len(rows)} ({time.time() - start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
