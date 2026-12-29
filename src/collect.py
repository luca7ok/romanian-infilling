import csv
import json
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


def sort_key(row: dict) -> tuple:
    init_len = row["init_len"]
    order = init_len if isinstance(init_len, int) else float("inf")
    return (row["dataset"], row["method"], row["checkpoint"], row["strip_diacritics"], order)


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
