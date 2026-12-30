import argparse
import csv
from dataclasses import dataclass
import importlib
import json
from pathlib import Path

from src.run import ALIASES
from src.run_all import CKPTS, OPTIONS

SHEET_COLUMNS = ("id", "phenomenon", "prefix", "suffix", "method", "prediction", "correct")


@dataclass
class GrammarConfig:
    input: Path = Path("data/grammar/ro_grammar.jsonl")
    output: Path = Path("results/grammar/sheet.csv")
    init_len: int = 4
    dataset_ckpt: str = "rowiki"
    model: str = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    seed: int = 42
    dry_run: bool = False


def planned_systems(dataset: str = "rowiki") -> list[tuple[str, str, Path | None, dict]]:
    sft = Path(CKPTS["sft", dataset])
    dreamon = Path(CKPTS["dreamon", dataset])
    cal_opts = dict(OPTIONS["cal", dataset])
    dreamon_opts = dict(OPTIONS["dreamon", dataset])
    return [
        ("oracle_base", "oracle", None, {}),
        ("oracle_sft", "oracle", sft, {}),
        ("fixed_base", "fixed", None, {}),
        ("fixed_sft", "fixed", sft, {}),
        ("cal_base", "cal", None, cal_opts),
        ("cal_sft", "cal", sft, cal_opts),
        ("dreamon", "dreamon", dreamon, dreamon_opts),
    ]


def write_sheet(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> GrammarConfig:
    d = GrammarConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=d.input)
    parser.add_argument("--output", type=Path, default=d.output)
    parser.add_argument("--init_len", type=int, default=d.init_len)
    parser.add_argument("--dataset_ckpt", default=d.dataset_ckpt)
    parser.add_argument("--model", default=d.model)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--dry_run", action="store_true")
    return GrammarConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    with open(cfg.input, encoding="utf-8") as handle:
        examples = [json.loads(line) for line in handle if line.strip()]
    ready = []
    for label, method, ckpt, opts in planned_systems(cfg.dataset_ckpt):
        if ckpt is not None and not ckpt.exists():
            print(f"skip {label}: missing {ckpt}")
            continue
        if "bias" in opts and not Path(opts["bias"]).exists():
            print(f"skip {label}: missing {opts['bias']}")
            continue
        ready.append((label, method, ckpt, opts))
    print(f"{len(ready)} systems x {len(examples)} examples", flush=True)
    if cfg.dry_run:
        for label, method, ckpt, opts in ready:
            print(f"  {label}: method={method} ckpt={ckpt} opts={opts}")
        return

    import dllm, peft, torch, transformers

    transformers.set_seed(cfg.seed)
    tokenizer = dllm.utils.get_tokenizer(model_name_or_path=cfg.model)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    by_ckpt: dict[Path | None, list[tuple[str, str, dict]]] = {}
    for label, method, ckpt, opts in ready:
        by_ckpt.setdefault(ckpt, []).append((label, method, opts))

    sheet_rows = []
    for ckpt, group in by_ckpt.items():
        model = dllm.utils.get_model(model_name_or_path=cfg.model)
        if ckpt is not None:
            model = peft.PeftModel.from_pretrained(model, str(ckpt)).merge_and_unload()
        model = model.to(device).eval()
        for label, method, opts in group:
            mod = importlib.import_module(f"src.methods.{ALIASES.get(method, method)}")
            for ex in examples:
                p_ids, s_ids = encode(ex["prefix"]), encode(ex["suffix"])
                length = len(encode(ex["middle"])) if method == "oracle" else cfg.init_len
                with torch.no_grad():
                    res = mod.fill(model, tokenizer, p_ids, s_ids, length, **opts)
                sheet_rows.append({
                    "id": ex["id"], "phenomenon": ex["phenomenon"],
                    "prefix": ex["prefix"], "suffix": ex["suffix"],
                    "method": label, "prediction": tokenizer.decode(res["middle_ids"]), "correct": "",
                })
    write_sheet(sheet_rows, cfg.output)
    print(f"wrote {len(sheet_rows)} rows -> {cfg.output}")


if __name__ == "__main__":
    main()
