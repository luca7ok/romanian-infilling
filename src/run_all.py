import argparse
import importlib.util
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from src.collect import collect, write_csv
from src.eval import write_summary
from src.run import ALIASES, RunConfig, output_path, parse_value

INIT_LENS = {"roc": (8, 16, 32), "rowiki": (8, 16, 32), "laroseda": (2, 4, 8, 16)}
CHECKPOINTS = {
    "fixed": ("base", "sft", "sft_adapt"),
    "oracle": ("base", "sft", "sft_adapt"),
    "cal": ("base", "sft", "sft_adapt"),
    "dreamon": ("dreamon",),
}
ROMANIAN = ("rowiki", "laroseda")
CKPTS = {
    "dreamon:roc": "checkpoints/dreamon_roc_1d_e3/checkpoint-final",
    "dreamon:rowiki": "checkpoints/dreamon_rowiki_d16/checkpoint-final",
    "dreamon:laroseda": "checkpoints/dreamon_laroseda_1d/checkpoint-final",
}
OPTIONS = {
    "dreamon": {"max_len": 64},
    "dreamon:rowiki": {"expand_bias": -1.0, "max_len": 100},
}


@dataclass
class RunAllConfig:
    methods: list[str] = field(default_factory=lambda: list(CHECKPOINTS))
    datasets: list[str] = field(default_factory=lambda: list(INIT_LENS))
    split: str = "test"
    limit: int | None = None
    results_dir: Path = Path("results")
    ckpt_pattern: str = "checkpoints/{kind}_{dataset}/checkpoint-final"
    ckpts: dict[str, str] = field(default_factory=lambda: dict(CKPTS))
    options: dict[str, dict[str, float | int | str]] = field(
        default_factory=lambda: {k: dict(v) for k, v in OPTIONS.items()}
    )
    dry_run: bool = False


@dataclass(frozen=True)
class Setting:
    method: str
    dataset: str
    kind: str
    init_len: str
    ckpt: Path | None


def checkpoint(cfg: RunAllConfig, kind: str, dataset: str) -> Path | None:
    if kind == "base":
        return None
    path = cfg.ckpts.get(f"{kind}:{dataset}") or cfg.ckpts.get(kind)
    return Path(path or cfg.ckpt_pattern.format(kind=kind, dataset=dataset))


def options_for(cfg: RunAllConfig, method: str, dataset: str) -> dict:
    return {**cfg.options.get(method, {}), **cfg.options.get(f"{method}:{dataset}", {})}


def settings(cfg: RunAllConfig) -> list[Setting]:
    found = []
    for dataset in cfg.datasets:
        for method in cfg.methods:
            lens = ("oracle",) if method == "oracle" else INIT_LENS[dataset]
            for kind in CHECKPOINTS[method]:
                ckpt = checkpoint(cfg, kind, dataset)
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
        options=options_for(cfg, setting.method, setting.dataset),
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
    if finished(run_config(cfg, setting)):
        return "done"
    module = ALIASES.get(setting.method, setting.method)
    if importlib.util.find_spec(f"src.methods.{module}") is None:
        return f"missing src/methods/{module}.py"
    if setting.ckpt is not None and not setting.ckpt.exists():
        return f"missing {setting.ckpt}"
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
        plain, stripped = summary_path(path), summary_path(path, True)
        if setting.dataset not in ROMANIAN or not plain.exists():
            continue
        if not stripped.exists() or stripped.stat().st_mtime < plain.stat().st_mtime:
            write_summary(path, strip_diacritics=True)


def parse_pairs(pairs: list[str], flag: str) -> list[tuple[str, str]]:
    parsed = []
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"{flag} expects key=value, got {pair!r}")
        parsed.append((key, value))
    return parsed


def parse_args() -> RunAllConfig:
    d = RunAllConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=list(CHECKPOINTS), default=d.methods)
    parser.add_argument("--datasets", nargs="+", choices=list(INIT_LENS), default=d.datasets)
    parser.add_argument("--split", default=d.split)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--results_dir", type=Path, default=d.results_dir)
    parser.add_argument("--ckpt_pattern", default=d.ckpt_pattern)
    parser.add_argument("--ckpt", action="append", default=[], metavar="KIND[:DATASET]=PATH")
    parser.add_argument(
        "--opt", action="append", default=[], metavar="METHOD[:DATASET]:KEY=VALUE"
    )
    parser.add_argument("--dry_run", action="store_true")
    args = vars(parser.parse_args())
    for key, value in parse_pairs(args.pop("ckpt"), "--ckpt"):
        d.ckpts[key] = value
    for key, value in parse_pairs(args.pop("opt"), "--opt"):
        scope, sep, name = key.rpartition(":")
        if not sep or not scope:
            raise SystemExit(f"--opt key needs a method, like dreamon:{key}")
        d.options.setdefault(scope, {})[name] = parse_value(value)
    return RunAllConfig(**args, ckpts=d.ckpts, options=d.options)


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
