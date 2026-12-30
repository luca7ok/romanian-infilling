import argparse
import importlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.eval import git_commit, write_summary

ALIASES = {"oracle": "fixed"}


@dataclass
class RunConfig:
    method: str
    dataset: str
    init_len: str = "32"
    ckpt: Path | None = None
    name: str | None = None
    split: str = "test"
    limit: int | None = None
    data_dir: Path = Path("data/processed")
    results_dir: Path = Path("results")
    model: str = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    options: dict[str, float | int | str] = field(default_factory=dict)
    batch_size: int = 16
    seed: int = 42


def parse_value(text: str) -> float | int | str:
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def parse_options(pairs: list[str]) -> dict[str, float | int | str]:
    options = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--opt expects key=value, got {pair!r}")
        options[key] = parse_value(value)
    return options


def run_name(cfg: RunConfig) -> str:
    if cfg.name is not None:
        name = cfg.name
    elif cfg.ckpt is None:
        name = "base"
    else:
        ckpt = cfg.ckpt.resolve()
        name = ckpt.parent.name if ckpt.name.startswith("checkpoint") else ckpt.name
    if cfg.limit is not None:
        name += f"-n{cfg.limit}"
    if cfg.split != "test":
        name += f"-{cfg.split}"
    return name


def output_path(cfg: RunConfig) -> Path:
    init = "oracle" if cfg.method == "oracle" else cfg.init_len
    folder = cfg.results_dir / cfg.dataset / cfg.method
    return folder / f"{run_name(cfg)}_L{init}.jsonl"


def load_rows(cfg: RunConfig) -> list[dict[str, str]]:
    path = cfg.data_dir / cfg.dataset / f"{cfg.split}.jsonl"
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return rows if cfg.limit is None else rows[: cfg.limit]


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--init_len", default="32")
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--model", default=RunConfig.model)
    parser.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--batch_size", type=int, default=RunConfig.batch_size)
    parser.add_argument("--seed", type=int, default=42)
    args = vars(parser.parse_args())
    args["options"] = parse_options(args.pop("opt"))
    cfg = RunConfig(**args)
    if cfg.method != "oracle" and not cfg.init_len.isdecimal():
        raise SystemExit("--init_len must be a positive integer")
    return cfg


def main() -> None:
    cfg = parse_args()
    module_name = ALIASES.get(cfg.method, cfg.method)
    try:
        method = importlib.import_module(f"src.methods.{module_name}")
    except ModuleNotFoundError as error:
        raise SystemExit(f"src/methods/{module_name}.py does not exist yet") from error

    import dllm
    import torch
    import transformers

    transformers.set_seed(cfg.seed)
    tokenizer = dllm.utils.get_tokenizer(model_name_or_path=cfg.model)
    model = dllm.utils.get_model(model_name_or_path=cfg.model)
    if cfg.ckpt is not None:
        import peft

        model = peft.PeftModel.from_pretrained(model, str(cfg.ckpt)).merge_and_unload()
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()

    rows = load_rows(cfg)
    path = output_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    start = time.time()
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    fill_batch = getattr(method, "fill_batch", None)
    with open(path, "w", encoding="utf-8") as handle:
        for first in range(0, len(rows), cfg.batch_size):
            batch = rows[first : first + cfg.batch_size]
            prefixes = [encode(row["prefix"]) for row in batch]
            suffixes = [encode(row["suffix"]) for row in batch]
            true_lens = [len(encode(row["middle"])) for row in batch]
            init_lens = true_lens if cfg.method == "oracle" else [int(cfg.init_len)] * len(batch)
            with torch.no_grad():
                if fill_batch is not None:
                    results = fill_batch(
                        model, tokenizer, prefixes, suffixes, init_lens, **cfg.options
                    )
                else:
                    results = [
                        method.fill(model, tokenizer, p, s, n, **cfg.options)
                        for p, s, n in zip(prefixes, suffixes, init_lens)
                    ]
            for row, true_len, result in zip(batch, true_lens, results):
                record = {
                    "id": row["id"],
                    "reference": row["middle"],
                    "prediction": tokenizer.decode(result["middle_ids"]),
                    "true_len": true_len,
                    "final_len": result["final_len"],
                    "n_forward": result["n_forward"],
                    "ckpt": None if cfg.ckpt is None else str(cfg.ckpt),
                    "git_commit": commit,
                    "options": cfg.options,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            done = first + len(batch)
            if done // 100 > first // 100 or done == len(rows):
                print(f"{done}/{len(rows)} {time.time() - start:.0f}s", flush=True)
    summary = write_summary(path)
    print(f"{path}\n{summary.read_text(encoding='utf-8')}")


if __name__ == "__main__":
    main()
