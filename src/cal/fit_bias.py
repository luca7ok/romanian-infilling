# Adapted from NiuHechang/Calibrated_Adaptive_Length (Apache-2.0).
# Changes: reads src/cal/collect.py JSONL, adds 5-example Phi / B / Phi_c plots.
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit


@dataclass
class FitBiasConfig:
    input: Path
    output: Path
    plot: Path | None = None
    exclude: int = 4
    n_plot: int = 5


def bias_curve(lengths: np.ndarray, a: float, b: float, c: float, d: float, e: float) -> np.ndarray:
    return a * np.exp(-b * lengths) + c * np.exp(-d * lengths) + e


def fit_bias(records: list[dict], exclude: int = 4) -> dict:
    buckets: dict[int, list[float]] = {}
    for rec in records:
        true_len = int(rec["true_len"])
        for k, val in rec["phi"].items():
            length = int(k)
            if abs(length - true_len) > exclude:
                buckets.setdefault(length, []).append(float(val))
    if len(buckets) < 5:
        raise ValueError(f"need at least 5 lengths after exclusion, got {len(buckets)}")
    lengths = np.array(sorted(buckets), dtype=float)
    means = np.array([np.mean(buckets[int(L)]) for L in lengths])
    sigmas = np.array([1.0 / np.sqrt(len(buckets[int(L)])) for L in lengths])
    popt, _ = curve_fit(
        bias_curve,
        lengths,
        means,
        p0=[1.0, 1.8, 0.6, 0.05, 0.3],
        sigma=sigmas,
        bounds=(0.0, [2.0, 5.0, 2.0, 1.0, 1.0]),
        maxfev=20000,
    )
    fitted = bias_curve(lengths, *popt)
    ss_res = float(np.sum((means - fitted) ** 2))
    ss_tot = float(np.sum((means - means.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    params = dict(zip(("a", "b", "c", "d", "e"), map(float, popt)))
    return {**params, "r2": r2, "n_examples": len(records), "exclude": exclude}


def plot_examples(records: list[dict], result: dict, out_path: Path, n_plot: int = 5) -> Path:
    sample = records[:n_plot]
    if not sample:
        raise ValueError("no records to plot")
    params = tuple(result[k] for k in ("a", "b", "c", "d", "e"))
    fig, axes = plt.subplots(1, len(sample), figsize=(3.6 * len(sample), 3.2), squeeze=False)
    for ax, rec in zip(axes[0], sample):
        xs = np.array(sorted(int(k) for k in rec["phi"]), dtype=float)
        phi = np.array([float(rec["phi"][str(int(L))]) for L in xs])
        bias = bias_curve(xs, *params)
        cal = phi / bias
        ax.plot(xs, phi, label="Phi(L)", color="#257de0", linewidth=1.4)
        ax.plot(xs, bias, label="B(L)", color="#666666", linestyle="--", linewidth=1.2)
        ax.axvline(int(rec["true_len"]), color="#00b894", linestyle=":", linewidth=1.4, label="L*")
        ax2 = ax.twinx()
        ax2.plot(xs, cal, label="Phi/B", color="#f47230", linewidth=1.4)
        ax.set_title(f"{rec['id']} (L*={rec['true_len']})", fontsize=8)
        ax.set_xlabel("L", fontsize=8)
        ax.tick_params(labelsize=7)
        ax2.tick_params(labelsize=7, colors="#f47230")
    axes[0][0].set_ylabel("Phi / B", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def parse_args() -> FitBiasConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--exclude", type=int, default=4)
    parser.add_argument("--n_plot", type=int, default=5)
    return FitBiasConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    with open(cfg.input, encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    result = fit_bias(records, exclude=cfg.exclude)
    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    cfg.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plot_path = cfg.plot or Path("results/plots") / f"cal_{cfg.output.stem}.png"
    plot_examples(records, result, plot_path, n_plot=cfg.n_plot)
    print(f"{cfg.output}\n{json.dumps(result, indent=2)}\nplot -> {plot_path}")


if __name__ == "__main__":
    main()
