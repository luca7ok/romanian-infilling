import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

SCALE = (1, 2, 3)


@dataclass
class ScoreConfig:
    sheet: Path = Path("results/human/sheet.csv")
    key: Path = Path("results/human/key.csv")
    output: Path = Path("results/human/summary.json")


def _parse_rating(raw: str) -> int | None:
    text = raw.strip()
    if not text:
        return None
    val = int(text)
    if val not in SCALE:
        raise ValueError(f"rating must be in {SCALE}, got {val}")
    return val


def cohen_kappa(a: list[int], b: list[int], weighted: bool = False) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    k = len(SCALE)
    idx = {cat: i for i, cat in enumerate(SCALE)}
    obs = [[0] * k for _ in range(k)]
    ca, cb = [0] * k, [0] * k
    for x, y in zip(a, b):
        i, j = idx[x], idx[y]
        obs[i][j] += 1
        ca[i] += 1
        cb[j] += 1
    max_d = (k - 1) ** 2
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / max_d if weighted else (0.0 if i == j else 1.0)
            num += w * (obs[i][j] / n)
            den += w * ((ca[i] / n) * (cb[j] / n))
    return 1.0 if den == 0.0 else 1.0 - num / den


def score_human_eval(sheet_path: Path, key_path: Path) -> dict:
    with open(key_path, encoding="utf-8") as kh:
        key_map = {row["item"]: row for row in csv.DictReader(kh)}
    with open(sheet_path, encoding="utf-8") as sh:
        rows = list(csv.DictReader(sh))

    per_method: dict[str, dict[str, list[int]]] = {}
    paired_a: list[int] = []
    paired_b: list[int] = []
    for row in rows:
        item = row["item"]
        if item not in key_map:
            raise KeyError(f"item {item!r} not found in {key_path}")
        method = key_map[item]["method"]
        bucket = per_method.setdefault(method, {"matei": [], "luca": [], "all": []})
        rm = _parse_rating(row.get("rating_matei", ""))
        rl = _parse_rating(row.get("rating_luca", ""))
        if rm is not None:
            bucket["matei"].append(rm)
            bucket["all"].append(rm)
        if rl is not None:
            bucket["luca"].append(rl)
            bucket["all"].append(rl)
        if rm is not None and rl is not None:
            paired_a.append(rm)
            paired_b.append(rl)

    mean = lambda vals: (sum(vals) / len(vals)) if vals else None
    methods_summary = {
        method: {
            "n_matei": len(b["matei"]),
            "mean_matei": mean(b["matei"]),
            "n_luca": len(b["luca"]),
            "mean_luca": mean(b["luca"]),
            "mean": mean(b["all"]),
        }
        for method, b in sorted(per_method.items())
    }
    exact = (
        sum(x == y for x, y in zip(paired_a, paired_b)) / len(paired_a)
        if paired_a else None
    )
    return {
        "methods": methods_summary,
        "agreement": {
            "n_both": len(paired_a),
            "exact": exact,
            "cohen_kappa": cohen_kappa(paired_a, paired_b, weighted=False) if paired_a else None,
            "weighted_kappa": cohen_kappa(paired_a, paired_b, weighted=True) if paired_a else None,
        },
    }


def parse_args() -> ScoreConfig:
    d = ScoreConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet", type=Path, default=d.sheet)
    parser.add_argument("--key", type=Path, default=d.key)
    parser.add_argument("--output", type=Path, default=d.output)
    return ScoreConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    summary = score_human_eval(cfg.sheet, cfg.key)
    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    cfg.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
