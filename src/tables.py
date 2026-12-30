import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

PHENOMENA = ("agreement", "article", "case", "diacritics")


@dataclass
class TablesConfig:
    csv: Path = Path("results/all.csv")
    grammar: Path = Path("results/grammar/sheet.csv")
    human: Path = Path("results/human/summary.json")
    output_dir: Path = Path("results/tables")


def _esc(text: str) -> str:
    return str(text).replace("_", r"\_")


def _wrap_table(colspec: str, header: str, body: list[str], caption: str, label: str) -> str:
    lines = [
        r"\begin{table}[t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{colspec}}}", r"\toprule", header + r" \\", r"\midrule",
        *[row + r" \\" for row in body], r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ]
    return "\n".join(lines)


def build_main_table(rows: list[dict]) -> str:
    kept = [r for r in rows if r["strip_diacritics"] == "False"]
    body = [
        " & ".join([
            _esc(r["dataset"]), _esc(r["method"]), _esc(r["checkpoint"]), _esc(r["init_len"]),
            f"{float(r['bleu2']):.3f}", f"{float(r['rouge_l']):.3f}",
            f"{float(r['length_error']):.2f}", f"{100 * float(r['exact_length']):.1f}\\%",
            f"{float(r['n_forward']):.1f}",
        ])
        for r in kept
    ]
    hdr = r"Dataset & Method & Ckpt & $L_{\text{init}}$ & BLEU-2 & ROUGE-L & Len err & Exact & Fwds"
    return _wrap_table("llllrrrrr", hdr, body, "Main automatic evaluation results.", "tab:main")


def build_diacritics_table(rows: list[dict]) -> str:
    by_key = {(r["dataset"], r["method"], r["checkpoint"], r["init_len"], r["strip_diacritics"]): r for r in rows}
    keys = sorted({k[:4] for k in by_key if k[0] in ("rowiki", "laroseda")})
    body = []
    for ds, method, ckpt, init_len in keys:
        raw, stripped = by_key.get((ds, method, ckpt, init_len, "False")), by_key.get((ds, method, ckpt, init_len, "True"))
        if not raw or not stripped:
            continue
        body.append(" & ".join([
            _esc(ds), _esc(method), _esc(ckpt), _esc(init_len),
            f"{float(raw['rouge_l']):.3f}", f"{float(stripped['rouge_l']):.3f}",
            f"{float(raw['bleu2']):.3f}", f"{float(stripped['bleu2']):.3f}",
        ]))
    hdr = r"Dataset & Method & Ckpt & $L_{\text{init}}$ & ROUGE-L & ROUGE-L (strip) & BLEU-2 & BLEU-2 (strip)"
    return _wrap_table("llllrrrr", hdr, body, "Romanian results with and without diacritics.", "tab:diacritics")


def build_grammar_table(sheet_path: Path) -> str | None:
    with open(sheet_path, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    counts: dict[str, dict[str, list[int]]] = {}
    for row in rows:
        raw = row.get("correct", "").strip().lower()
        if not raw:
            continue
        val = 1 if raw in ("1", "true", "yes", "y") else 0
        counts.setdefault(row["method"], {}).setdefault(row["phenomenon"], []).append(val)
    if not counts:
        return None
    body = []
    for method in sorted(counts):
        cells = [_esc(method)]
        all_vals = []
        for phen in PHENOMENA:
            vals = counts[method].get(phen, [])
            all_vals.extend(vals)
            cells.append(f"{100 * sum(vals) / len(vals):.1f}\\%" if vals else "--")
        cells.append(f"{100 * sum(all_vals) / len(all_vals):.1f}\\%" if all_vals else "--")
        body.append(" & ".join(cells))
    hdr = "Method & " + " & ".join(p.capitalize() for p in PHENOMENA) + " & Overall"
    return _wrap_table("lrrrrr", hdr, body, "Grammar test accuracy by phenomenon.", "tab:grammar")


def build_human_table(summary_path: Path) -> str:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    fmt = lambda v: "--" if v is None else f"{v:.2f}"
    body = [
        f"{_esc(m)} & {fmt(s['mean_matei'])} & {fmt(s['mean_luca'])} & {fmt(s['mean'])}"
        for m, s in sorted(data["methods"].items())
    ]
    ag = data["agreement"]
    cap = (
        f"Human evaluation (1--3 scale). Agreement (n={ag['n_both']}): "
        f"exact={fmt(ag['exact'])}, $\\kappa$={fmt(ag['cohen_kappa'])}, "
        f"$\\kappa_w$={fmt(ag['weighted_kappa'])}."
    )
    return _wrap_table("lrrr", "Method & Matei & Luca & Mean", body, cap, "tab:human")


def generate_tables(cfg: TablesConfig) -> list[Path]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    if cfg.csv.exists():
        with open(cfg.csv, encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for name, content in (("main.tex", build_main_table(rows)), ("diacritics.tex", build_diacritics_table(rows))):
            path = cfg.output_dir / name
            path.write_text(content, encoding="utf-8")
            written.append(path)
    if cfg.grammar.exists():
        tex = build_grammar_table(cfg.grammar)
        if tex is not None:
            path = cfg.output_dir / "grammar.tex"
            path.write_text(tex, encoding="utf-8")
            written.append(path)
    if cfg.human.exists():
        path = cfg.output_dir / "human.tex"
        path.write_text(build_human_table(cfg.human), encoding="utf-8")
        written.append(path)
    return written


def parse_args() -> TablesConfig:
    d = TablesConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=d.csv)
    parser.add_argument("--grammar", type=Path, default=d.grammar)
    parser.add_argument("--human", type=Path, default=d.human)
    parser.add_argument("--output_dir", type=Path, default=d.output_dir)
    return TablesConfig(**vars(parser.parse_args()))


def main() -> None:
    for path in generate_tables(parse_args()):
        print(path)


if __name__ == "__main__":
    main()
