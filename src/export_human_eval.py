import argparse
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import random

SHEET_COLS = ("item", "prefix", "prediction", "suffix", "rating_matei", "rating_luca")
KEY_COLS = ("item", "id", "method", "source")


def default_systems(init_len: int) -> list[str]:
    return [
        f"fixed_sft=fixed/sft_L{init_len}.jsonl",
        f"cal_sft=cal/sft_L{init_len}.jsonl",
        f"dreamon=dreamon/dreamon_L{init_len}.jsonl",
        "oracle_sft=oracle/sft_Loracle.jsonl",
    ]


@dataclass
class ExportConfig:
    data: Path = Path("data/processed/rowiki/test.jsonl")
    results_dir: Path = Path("results/rowiki")
    output: Path = Path("results/human/sheet.csv")
    key: Path = Path("results/human/key.csv")
    n: int = 50
    init_len: int = 16
    systems: list[str] = field(default_factory=list)
    seed: int = 42


def parse_systems(specs: list[str], results_dir: Path) -> list[tuple[str, Path]]:
    parsed = []
    for spec in specs:
        label, sep, rel = spec.partition("=")
        if not sep or not label or not rel:
            raise ValueError(f"expected label=relative/path.jsonl, got {spec!r}")
        path = Path(rel) if Path(rel).is_absolute() else results_dir / rel
        if not path.exists():
            raise FileNotFoundError(f"missing predictions for {label}: {path}")
        parsed.append((label, path))
    return parsed


def load_jsonl_by_id(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as handle:
        return {row["id"]: row for line in handle if line.strip() for row in (json.loads(line),)}


def export_human_eval(cfg: ExportConfig) -> tuple[int, int]:
    specs = cfg.systems or default_systems(cfg.init_len)
    systems = parse_systems(specs, cfg.results_dir)
    source_rows = load_jsonl_by_id(cfg.data)
    preds = {label: load_jsonl_by_id(path) for label, path in systems}

    common = sorted(set(source_rows).intersection(*preds.values()))
    if not common:
        raise ValueError("no overlapping example ids across data and result files")
    rng = random.Random(cfg.seed)
    chosen_ids = rng.sample(common, min(cfg.n, len(common)))

    entries = []
    for ex_id in chosen_ids:
        src = source_rows[ex_id]
        for label, path in systems:
            entries.append({
                "id": ex_id, "method": label, "source": str(path),
                "prefix": src["prefix"], "suffix": src["suffix"],
                "prediction": preds[label][ex_id]["prediction"],
            })
    rng.shuffle(entries)

    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    cfg.key.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.output, "w", encoding="utf-8", newline="") as sh, open(
        cfg.key, "w", encoding="utf-8", newline=""
    ) as kh:
        sw = csv.DictWriter(sh, fieldnames=SHEET_COLS)
        kw = csv.DictWriter(kh, fieldnames=KEY_COLS)
        sw.writeheader()
        kw.writeheader()
        for idx, entry in enumerate(entries, start=1):
            item = f"H{idx:04d}"
            sw.writerow({
                "item": item, "prefix": entry["prefix"], "prediction": entry["prediction"],
                "suffix": entry["suffix"], "rating_matei": "", "rating_luca": "",
            })
            kw.writerow({"item": item, "id": entry["id"], "method": entry["method"], "source": entry["source"]})
    return len(chosen_ids), len(entries)


def parse_args() -> ExportConfig:
    d = ExportConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=d.data)
    parser.add_argument("--results_dir", type=Path, default=d.results_dir)
    parser.add_argument("--output", type=Path, default=d.output)
    parser.add_argument("--key", type=Path, default=d.key)
    parser.add_argument("--n", type=int, default=d.n)
    parser.add_argument("--init_len", type=int, default=d.init_len)
    parser.add_argument("--systems", nargs="+", default=[])
    parser.add_argument("--seed", type=int, default=d.seed)
    return ExportConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    n_ids, n_items = export_human_eval(cfg)
    print(f"exported {n_items} blinded items ({n_ids} examples) -> {cfg.output} (key: {cfg.key})")


if __name__ == "__main__":
    main()
