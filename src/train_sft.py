import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.eval import git_commit

PROJECTIONS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"


@dataclass
class TrainConfig:
    output_dir: Path
    dataset: list[str] = field(default_factory=lambda: ["rowiki"])
    data_dir: Path = Path("data/processed")
    model: str = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    dreamon: bool = False
    time_weight: str = "inverse"
    max_delete: int = 64
    no_delete_prob: float = 0.0
    merge_prob: float = 0.5
    random_merge: bool = False
    one_direction: bool = False
    static_prob: float = 0.4
    lora_r: int = 32
    lora_alpha: int = 64
    modules_to_save: str | None = None
    max_length: int = 192
    learning_rate: float = 2e-4
    epochs: float = 1.0
    max_steps: int = -1
    batch_size: int = 16
    grad_accum: int = 1
    train_limit: int | None = None
    eval_split: str = "dev"
    eval_limit: int | None = 500
    eval_steps: float = 0.1
    seed: int = 42


def load_rows(cfg: TrainConfig, split: str, limit: int | None) -> list[dict[str, str]]:
    rows = []
    for name in cfg.dataset:
        path = cfg.data_dir / name / f"{split}.jsonl"
        with open(path, encoding="utf-8") as handle:
            for i, line in enumerate(handle):
                if limit is not None and i == limit:
                    break
                rows.append(json.loads(line))
    return rows


def parse_args() -> TrainConfig:
    d = TrainConfig(output_dir=Path())
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--dataset", nargs="+", default=d.dataset)
    parser.add_argument("--data_dir", type=Path, default=d.data_dir)
    parser.add_argument("--model", default=d.model)
    parser.add_argument("--dreamon", action="store_true")
    parser.add_argument(
        "--time_weight", choices=("inverse", "linear"), default=d.time_weight
    )
    parser.add_argument("--max_delete", type=int, default=d.max_delete)
    parser.add_argument("--no_delete_prob", type=float, default=d.no_delete_prob)
    parser.add_argument("--merge_prob", type=float, default=d.merge_prob)
    parser.add_argument("--random_merge", action="store_true")
    parser.add_argument("--one_direction", action="store_true")
    parser.add_argument("--static_prob", type=float, default=d.static_prob)
    parser.add_argument("--lora_r", type=int, default=d.lora_r)
    parser.add_argument("--lora_alpha", type=int, default=d.lora_alpha)
    parser.add_argument("--modules_to_save", default=d.modules_to_save)
    parser.add_argument("--max_length", type=int, default=d.max_length)
    parser.add_argument("--learning_rate", type=float, default=d.learning_rate)
    parser.add_argument("--epochs", type=float, default=d.epochs)
    parser.add_argument("--max_steps", type=int, default=d.max_steps)
    parser.add_argument("--batch_size", type=int, default=d.batch_size)
    parser.add_argument("--grad_accum", type=int, default=d.grad_accum)
    parser.add_argument("--train_limit", type=int, default=d.train_limit)
    parser.add_argument("--eval_split", default=d.eval_split)
    parser.add_argument("--eval_limit", type=int, default=d.eval_limit)
    parser.add_argument("--eval_steps", type=float, default=d.eval_steps)
    parser.add_argument("--seed", type=int, default=d.seed)
    return TrainConfig(**vars(parser.parse_args()))


def dreamon_trainer(
    cfg: TrainConfig,
    tokenizer,
    model,
    args,
    train_rows: list[dict[str, str]],
    eval_rows: list[dict[str, str]],
):
    from src.dreamon.dataset import (
        DreamOnCollator,
        DreamOnDataset,
        NoiseConfig,
        load_expand_id,
    )
    from src.dreamon.trainer import DreamOnTrainer

    expand_id = load_expand_id(tokenizer)
    noise = NoiseConfig(
        max_delete=cfg.max_delete,
        no_delete_prob=cfg.no_delete_prob,
        merge_prob=cfg.merge_prob,
        random_merge=cfg.random_merge,
        one_direction=cfg.one_direction,
        static_prob=cfg.static_prob,
    )
    return DreamOnTrainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        train_dataset=DreamOnDataset(train_rows, tokenizer, expand_id, noise),
        eval_dataset=DreamOnDataset(
            eval_rows, tokenizer, expand_id, noise, seed=cfg.seed
        ),
        data_collator=DreamOnCollator(tokenizer.pad_token_id),
        expand_id=expand_id,
        time_weight=cfg.time_weight,
    )


def sft_trainer(
    cfg: TrainConfig,
    tokenizer,
    model,
    args,
    train_rows: list[dict[str, str]],
    eval_rows: list[dict[str, str]],
):
    import dllm

    from src.infill_data import InfillCollator, InfillDataset

    tokenizer.padding_side = "right"
    return dllm.core.trainers.MDLMTrainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        train_dataset=InfillDataset(train_rows, tokenizer, cfg.max_length),
        eval_dataset=InfillDataset(eval_rows, tokenizer, cfg.max_length),
        data_collator=InfillCollator(tokenizer.pad_token_id),
    )


def main() -> None:
    cfg = parse_args()
    commit = git_commit()

    import dllm
    import torch
    import transformers

    transformers.set_seed(cfg.seed)
    tokenizer = dllm.utils.get_tokenizer(model_name_or_path=cfg.model)
    model = dllm.utils.get_model(
        dllm.utils.ModelArguments(
            model_name_or_path=cfg.model,
            lora=True,
            target_modules=PROJECTIONS,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            modules_to_save=cfg.modules_to_save,
        )
    )
    args = dllm.core.trainers.MDLMConfig(
        output_dir=str(cfg.output_dir),
        report_to="none",
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        eval_steps=cfg.eval_steps,
        save_strategy="no",
        remove_unused_columns=False,
        seed=cfg.seed,
    )
    make_trainer = dreamon_trainer if cfg.dreamon else sft_trainer
    trainer = make_trainer(
        cfg,
        tokenizer,
        model,
        args,
        load_rows(cfg, "train", cfg.train_limit),
        load_rows(cfg, cfg.eval_split, cfg.eval_limit),
    )
    trainer.train()
    metrics = trainer.evaluate()
    final = cfg.output_dir / "checkpoint-final"
    trainer.save_model(str(final))
    record = {
        "config": asdict(cfg),
        "git_commit": commit,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30,
        "metrics": metrics,
        "log": trainer.state.log_history,
    }
    (final / "training.json").write_text(
        json.dumps(record, default=str, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics | {"peak_gpu_gb": record["peak_gpu_gb"]}, indent=2))
    if cfg.dreamon and metrics.get("eval_expand_predicted") == 0:
        print("[expand] was never predicted: retry with --modules_to_save")


if __name__ == "__main__":
    main()
