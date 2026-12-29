import argparse
import json
import math
import re
import subprocess
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

WORD = re.compile(r"[^\W_]+")
CEDILLA_TO_COMMA = str.maketrans("şŞţŢ", "șȘțȚ")
RUN_NAME = re.compile(r"(?P<checkpoint>.+)_L(?P<init_len>[^_]+)")
METRICS = ("bleu2", "rouge_l", "length_error", "exact_length", "n_forward")


@dataclass
class EvalConfig:
    results: list[Path]
    strip_diacritics: bool = False


def remove_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def words(text: str, strip_diacritics: bool = False) -> list[str]:
    text = unicodedata.normalize("NFC", text).translate(CEDILLA_TO_COMMA)
    if strip_diacritics:
        text = remove_diacritics(text)
    return WORD.findall(text.lower())


def ngram_precision(reference: list[str], prediction: list[str], n: int) -> float:
    ref_counts = Counter(zip(*(reference[i:] for i in range(n))))
    pred_counts = Counter(zip(*(prediction[i:] for i in range(n))))
    total = sum(pred_counts.values())
    return (pred_counts & ref_counts).total() / total if total else 0.0


def bleu2(reference: list[str], prediction: list[str]) -> float:
    if not reference or not prediction:
        return float(reference == prediction)
    orders = range(1, min(2, len(reference)) + 1)
    precisions = [ngram_precision(reference, prediction, n) for n in orders]
    if min(precisions) == 0:
        return 0.0
    brevity = min(1.0, math.exp(1 - len(reference) / len(prediction)))
    return brevity * math.prod(precisions) ** (1 / len(precisions))


def lcs_length(a: list[str], b: list[str]) -> int:
    row = [0] * (len(b) + 1)
    for x in a:
        diagonal = 0
        for j, y in enumerate(b, start=1):
            above = row[j]
            row[j] = diagonal + 1 if x == y else max(above, row[j - 1])
            diagonal = above
    return row[-1]


def rouge_l(reference: list[str], prediction: list[str], beta: float = 1.0) -> float:
    if not reference or not prediction:
        return float(reference == prediction)
    lcs = lcs_length(reference, prediction)
    if lcs == 0:
        return 0.0
    recall, precision = lcs / len(reference), lcs / len(prediction)
    return (1 + beta**2) * recall * precision / (recall + beta**2 * precision)


def score_example(row: dict, strip_diacritics: bool = False) -> dict[str, float]:
    reference = words(row["reference"], strip_diacritics)
    prediction = words(row["prediction"], strip_diacritics)
    return {
        "bleu2": bleu2(reference, prediction),
        "rouge_l": rouge_l(reference, prediction),
        "length_error": abs(row["final_len"] - row["true_len"]),
        "exact_length": float(row["final_len"] == row["true_len"]),
        "n_forward": row["n_forward"],
    }


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def describe_run(path: Path) -> dict[str, str | int | None]:
    path = path.resolve()
    match = RUN_NAME.fullmatch(path.stem)
    init_len = match["init_len"] if match else None
    return {
        "dataset": path.parent.parent.name,
        "method": path.parent.name,
        "checkpoint": match["checkpoint"] if match else path.stem,
        "init_len": int(init_len) if init_len and init_len.isdecimal() else init_len,
    }


def summarize(path: Path, strip_diacritics: bool = False) -> dict:
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError(f"{path} has no results")
    scores = [score_example(row, strip_diacritics) for row in rows]
    means = {m: math.fsum(s[m] for s in scores) / len(scores) for m in METRICS}
    return {
        **describe_run(path),
        "strip_diacritics": strip_diacritics,
        "n_examples": len(rows),
        **means,
        "git_commit": rows[0].get("git_commit") or git_commit(),
    }


def write_summary(path: Path, strip_diacritics: bool = False) -> Path:
    suffix = ".stripped.summary.json" if strip_diacritics else ".summary.json"
    output = path.with_name(path.stem + suffix)
    summary = summarize(path, strip_diacritics)
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output


def parse_args() -> EvalConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--strip_diacritics", action="store_true")
    return EvalConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    for path in cfg.results:
        output = write_summary(path, cfg.strip_diacritics)
        print(f"{output}\n{output.read_text(encoding='utf-8')}")


if __name__ == "__main__":
    main()
