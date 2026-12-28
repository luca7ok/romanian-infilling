import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

COLUMNS = (
    "dataset",
    "method",
    "checkpoint",
    "init_len",
    "strip_diacritics",
    "n_examples",
    "bleu2",
    "rouge_l",
    "length_error",
    "exact_length",
    "n_forward",
    "git_commit",
)


@dataclass
class CollectConfig:
    results_dir: Path = Path("results")
    output: Path = Path("results/all.csv")


def sort_key(row: dict) -> tuple:
    init_len = row["init_len"]
    is_number = isinstance(init_len, int)
    return (
        row["dataset"],
        row["method"],
        row["checkpoint"],
        row["strip_diacritics"],
        not is_number,
        init_len if is_number else 0,
        str(init_len),
    )


def collect(results_dir: Path) -> list[dict]:
    paths = results_dir.rglob("*.summary.json")
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    return sorted(rows, key=sort_key)


def write_csv(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> CollectConfig:
    defaults = CollectConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=defaults.results_dir)
    parser.add_argument("--output", type=Path, default=defaults.output)
    return CollectConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    rows = collect(cfg.results_dir)
    write_csv(rows, cfg.output)
    print(f"{len(rows)} summaries -> {cfg.output}")


if __name__ == "__main__":
    main()
