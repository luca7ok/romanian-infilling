import argparse
import importlib.util
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from src.collect import collect, write_csv
from src.eval import write_summary
from src.run import ALIASES, RunConfig, output_path

INIT_LENS = {"roc": (8, 16, 32), "rowiki": (8, 16, 32), "laroseda": (2, 4, 8, 16)}
CHECKPOINTS = {
    "fixed": ("base", "sft"),
    "oracle": ("base", "sft"),
    "cal": ("base", "sft"),
    "dreamon": ("dreamon",),
}
ROMANIAN = ("rowiki", "laroseda")
CKPTS = {
    ("sft", "roc"): "checkpoints/sft_roc/checkpoint-final",
    ("sft", "rowiki"): "checkpoints/sft_rowiki/checkpoint-final",
    ("sft", "laroseda"): "checkpoints/sft_laroseda/checkpoint-final",
    ("dreamon", "roc"): "checkpoints/dreamon_roc_1d_e3/checkpoint-final",
    ("dreamon", "rowiki"): "checkpoints/dreamon_rowiki_d16/checkpoint-final",
    ("dreamon", "laroseda"): "checkpoints/dreamon_laroseda_1d/checkpoint-final",
}
OPTIONS = {
    ("dreamon", "roc"): {"max_len": 64},
    ("dreamon", "rowiki"): {"max_len": 100, "expand_bias": -1.0},
    ("dreamon", "laroseda"): {"max_len": 64},
    ("cal", "roc"): {"bias": "configs/bias_en.json", "max_len": 64, "dstep": 2},
    ("cal", "rowiki"): {"bias": "configs/bias_ro.json", "max_len": 100, "dstep": 2},
    ("cal", "laroseda"): {"bias": "configs/bias_ro.json", "max_len": 32, "dstep": 2},
}


@dataclass
class RunAllConfig:
    methods: list[str] = field(default_factory=lambda: list(CHECKPOINTS))
    datasets: list[str] = field(default_factory=lambda: list(INIT_LENS))
    split: str = "test"
    limit: int | None = None
    results_dir: Path = Path("results")
    ckpts: dict[tuple[str, str], str] = field(default_factory=lambda: dict(CKPTS))
    options: dict[tuple[str, str], dict] = field(default_factory=lambda: dict(OPTIONS))
    dry_run: bool = False


@dataclass(frozen=True)
class Setting:
    method: str
    dataset: str
    kind: str
    init_len: str
    ckpt: Path | None


def settings(cfg: RunAllConfig) -> list[Setting]:
    found = []
    for dataset in cfg.datasets:
        for method in cfg.methods:
            lens = ("oracle",) if method == "oracle" else INIT_LENS[dataset]
            for kind in CHECKPOINTS[method]:
                ckpt = None if kind == "base" else Path(cfg.ckpts[kind, dataset])
                found += [Setting(method, dataset, kind, str(n), ckpt) for n in lens]
    return found


def run_config(cfg: RunAllConfig, setting: Setting) -> RunConfig:
    return RunConfig(
        method=setting.method,
        dataset=setting.dataset,
        init_len=setting.init_len,
        ckpt=setting.ckpt,
        name=setting.kind,
        split=cfg.split,
        limit=cfg.limit,
        results_dir=cfg.results_dir,
        options=dict(cfg.options.get((setting.method, setting.dataset), {})),
    )


def summary_path(path: Path, stripped: bool = False) -> Path:
    suffix = ".stripped.summary.json" if stripped else ".summary.json"
    return path.with_name(path.stem + suffix)


def finished(run: RunConfig) -> bool:
    path = output_path(run)
    if not summary_path(path).exists():
        return False
    with open(path, encoding="utf-8") as handle:
        row = json.loads(handle.readline())
    ckpt = None if run.ckpt is None else str(run.ckpt)
    return row.get("ckpt") == ckpt and row.get("options") == run.options


def status(cfg: RunAllConfig, setting: Setting) -> str:
    run = run_config(cfg, setting)
    if finished(run):
        return "done"
    module = ALIASES.get(setting.method, setting.method)
    if importlib.util.find_spec(f"src.methods.{module}") is None:
        return f"missing src/methods/{module}.py"
    if setting.ckpt is not None and not setting.ckpt.exists():
        return f"missing {setting.ckpt}"
    bias = run.options.get("bias")
    if bias is not None and not Path(bias).exists():
        return f"missing {bias}"
    return "todo"


def command(run: RunConfig) -> list[str]:
    cmd = [sys.executable, "-m", "src.run", "--method", run.method]
    cmd += ["--dataset", run.dataset, "--split", run.split, "--name", run.name]
    cmd += ["--results_dir", str(run.results_dir)]
    if run.method != "oracle":
        cmd += ["--init_len", run.init_len]
    if run.ckpt is not None:
        cmd += ["--ckpt", str(run.ckpt)]
    if run.limit is not None:
        cmd += ["--limit", str(run.limit)]
    for key, value in run.options.items():
        cmd += ["--opt", f"{key}={value}"]
    return cmd


def write_stripped(cfg: RunAllConfig, planned: list[Setting]) -> None:
    for setting in planned:
        path = output_path(run_config(cfg, setting))
        if setting.dataset in ROMANIAN and summary_path(path).exists():
            write_summary(path, strip_diacritics=True)


def parse_args() -> RunAllConfig:
    d = RunAllConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=list(CHECKPOINTS), default=d.methods)
    parser.add_argument("--datasets", nargs="+", choices=list(INIT_LENS), default=d.datasets)
    parser.add_argument("--split", default=d.split)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--results_dir", type=Path, default=d.results_dir)
    parser.add_argument("--dry_run", action="store_true")
    return RunAllConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    planned = settings(cfg)
    states = [status(cfg, s) for s in planned]
    todo = [s for s, state in zip(planned, states) if state == "todo"]
    for setting, state in zip(planned, states):
        if state != "todo":
            print(f"skip {setting.dataset} {setting.method} {setting.kind} L{setting.init_len}: {state}")
    print(f"{len(todo)} to run, {len(planned) - len(todo)} skipped", flush=True)
    if cfg.dry_run:
        for setting in todo:
            print(" ".join(command(run_config(cfg, setting))))
        return

    failed = []
    for i, setting in enumerate(todo, start=1):
        run = run_config(cfg, setting)
        print(f"[{i}/{len(todo)}] {output_path(run)}", flush=True)
        if subprocess.run(command(run)).returncode != 0:
            failed.append(output_path(run))
    write_stripped(cfg, planned)
    output = cfg.results_dir / "all.csv"
    rows = collect(cfg.results_dir)
    write_csv(rows, output)
    print(f"{len(rows)} summaries -> {output}")
    if failed:
        print("failed:\n" + "\n".join(str(path) for path in failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
