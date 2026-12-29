import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

METHODS = {
    "fixed": ("Fixed", "#257de0"),
    "cal": ("CAL", "#f47230"),
    "dreamon": ("DreamOn", "#00b894"),
}
ORACLE_COLOR = "#666666"
STYLES = {"base": ("-", "o"), "sft": ("--", "s"), "sft_adapt": (":", "^"), "dreamon": ("-", "D")}
METRIC_NAMES = {
    "rouge_l": "ROUGE-L",
    "bleu2": "BLEU-2",
    "exact_length": "Exact-length rate",
    "length_error": "Length error (tokens)",
    "n_forward": "Forward passes",
}
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


@dataclass
class PlotConfig:
    csv: Path = Path("results/all.csv")
    output_dir: Path = Path("results/plots")
    metrics: list[str] = field(default_factory=lambda: ["rouge_l", "bleu2", "exact_length", "length_error"])
    datasets: list[str] = field(default_factory=lambda: ["roc", "rowiki", "laroseda"])
    checkpoints: list[str] = field(default_factory=lambda: list(STYLES))
    stripped: bool = False


def load_rows(cfg: PlotConfig) -> list[dict]:
    with open(cfg.csv, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    stripped = str(cfg.stripped)
    return [
        r for r in rows
        if r["checkpoint"] in cfg.checkpoints and r["strip_diacritics"] == stripped
    ]


def label(method: str, kind: str) -> str:
    name = "Oracle" if method == "oracle" else METHODS[method][0]
    return name if kind == "dreamon" else f"{name} ({kind})"


def draw_panel(ax, rows: list[dict], metric: str) -> list[int]:
    lengths = set()
    lines = {}
    for row in rows:
        if row["method"] in METHODS and row["init_len"].isdecimal():
            n = int(row["init_len"])
            lengths.add(n)
            lines.setdefault((row["method"], row["checkpoint"]), []).append((n, float(row[metric])))
    order = lambda key: (list(METHODS).index(key[0]), key[1] not in STYLES, key[1])
    for method, kind in sorted(lines, key=order):
        points = sorted(lines[method, kind])
        style, marker = STYLES.get(kind, ("-", "o"))
        ax.plot(
            [p[0] for p in points], [p[1] for p in points],
            color=METHODS[method][1], linestyle=style, marker=marker,
            linewidth=1.75, markersize=6, label=label(method, kind),
        )
    for row in rows:
        if row["method"] == "oracle":
            style, _ = STYLES.get(row["checkpoint"], ("-", "o"))
            ax.axhline(
                float(row[metric]), color=ORACLE_COLOR, linestyle=style,
                linewidth=1.25, label=label("oracle", row["checkpoint"]),
            )
    return sorted(lengths)


def legend_columns(handles: dict) -> list[list[tuple]]:
    columns = {}
    for text, handle in handles.items():
        columns.setdefault(text.split(" (")[0], []).append((handle, text))
    return [columns[name] for name in ("Fixed", "CAL", "Oracle", "DreamOn") if name in columns]


def plot_metric(cfg: PlotConfig, rows: list[dict], metric: str) -> list[Path]:
    fig, axes = plt.subplots(1, len(cfg.datasets), figsize=(3.4 * len(cfg.datasets), 3.4), squeeze=False)
    handles = {}
    for ax, dataset in zip(axes[0], cfg.datasets):
        lengths = draw_panel(ax, [r for r in rows if r["dataset"] == dataset], metric)
        ax.set_title(dataset, color=INK, fontsize=10)
        ax.set_xlabel("Initial length", color=MUTED, fontsize=9)
        ax.set_xscale("log", base=2)
        if lengths:
            ax.set_xticks(lengths, [str(n) for n in lengths])
            ax.minorticks_off()
        else:
            ax.text(0.5, 0.5, "no results yet", transform=ax.transAxes, ha="center", color=MUTED)
            ax.set_xticks([])
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        for handle, text in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(text, handle)
    axes[0][0].set_ylabel(METRIC_NAMES.get(metric, metric), color=INK, fontsize=9)
    columns = legend_columns(handles)
    rows = max((len(c) for c in columns), default=0)
    if columns:
        blank = Line2D([], [], alpha=0)
        padded = [entry for c in columns for entry in c + [(blank, "")] * (rows - len(c))]
        fig.legend(
            [h for h, _ in padded], [t for _, t in padded], loc="upper center",
            ncol=len(columns), frameon=False, fontsize=8, labelcolor=INK,
        )
    fig.tight_layout(rect=(0, 0, 1, 0.97 - 0.055 * rows))
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    name = f"{metric}_stripped" if cfg.stripped else metric
    paths = [cfg.output_dir / f"{name}.{ext}" for ext in ("png", "pdf")]
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return paths


def parse_args() -> PlotConfig:
    d = PlotConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=d.csv)
    parser.add_argument("--output_dir", type=Path, default=d.output_dir)
    parser.add_argument("--metrics", nargs="+", choices=list(METRIC_NAMES), default=d.metrics)
    parser.add_argument("--datasets", nargs="+", default=d.datasets)
    parser.add_argument("--checkpoints", nargs="+", default=d.checkpoints)
    parser.add_argument("--stripped", action="store_true")
    return PlotConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    rows = load_rows(cfg)
    for metric in cfg.metrics:
        for path in plot_metric(cfg, rows, metric):
            print(path)


if __name__ == "__main__":
    main()
