import json
import os
from pathlib import Path

from src.run import output_path
from src.run_all import RunAllConfig, command, run_config, settings, status, write_stripped


def test_every_combination_is_planned():
    planned = settings(RunAllConfig())
    count = lambda **kw: sum(all(getattr(s, k) == v for k, v in kw.items()) for s in planned)
    assert count(dataset="roc") == 3 * 3 + 3 + 3 * 3 + 3
    assert count(dataset="laroseda") == 3 * 4 + 3 + 3 * 4 + 4
    assert count(method="oracle", dataset="rowiki") == 3
    assert {s.init_len for s in planned if s.dataset == "laroseda"} == {"2", "4", "8", "16", "oracle"}
    assert {s.kind for s in planned if s.method == "dreamon"} == {"dreamon"}
    assert all(s.ckpt is None for s in planned if s.kind == "base")


def test_checkpoint_and_option_lookup():
    cfg = RunAllConfig(ckpts={"sft": "ckpt/sft_all", "sft:roc": "ckpt/sft_roc"})
    ckpt = {(s.kind, s.dataset): s.ckpt for s in settings(cfg)}
    assert ckpt["sft", "roc"] == Path("ckpt/sft_roc")
    assert ckpt["sft", "rowiki"] == Path("ckpt/sft_all")
    assert ckpt["sft_adapt", "rowiki"] == Path("checkpoints/sft_adapt_rowiki/checkpoint-final")
    runs = {(s.method, s.dataset): run_config(cfg, s) for s in settings(cfg)}
    assert runs["dreamon", "rowiki"].options == {"max_len": 100, "expand_bias": -1.0}
    assert runs["dreamon", "roc"].options == {"max_len": 64}
    assert runs["fixed", "roc"].options == {}


def test_command_and_names(tmp_path):
    cfg = RunAllConfig(results_dir=tmp_path, limit=5)
    planned = settings(cfg)
    oracle = next(s for s in planned if s.method == "oracle" and s.kind == "sft")
    cmd = command(run_config(cfg, oracle))
    assert "--init_len" not in cmd and cmd[cmd.index("--limit") + 1] == "5"
    assert output_path(run_config(cfg, oracle)).name == "sft-n5_Loracle.jsonl"
    dreamon = next(s for s in planned if s.method == "dreamon" and s.init_len == "8")
    cmd = command(run_config(cfg, dreamon))
    assert cmd[cmd.index("--opt") + 1] == "max_len=64"
    assert cmd[cmd.index("--init_len") + 1] == "8"


def test_status_skips_finished_and_missing(tmp_path):
    cfg = RunAllConfig(results_dir=tmp_path, ckpts={"dreamon": str(tmp_path)}, ckpt_pattern=str(tmp_path / "none"))
    planned = {(s.method, s.kind, s.dataset, s.init_len): s for s in settings(cfg)}
    dreamon = planned["dreamon", "dreamon", "rowiki", "8"]
    assert status(cfg, dreamon) == "todo"
    assert status(cfg, planned["fixed", "sft", "roc", "8"]).startswith("missing")
    run = run_config(cfg, dreamon)
    path = output_path(run)
    path.parent.mkdir(parents=True)
    row = {"reference": " Ce faceţi?", "prediction": " ce faceti", "true_len": 4, "final_len": 3}
    row |= {"n_forward": 9, "ckpt": str(tmp_path), "options": run.options}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    summary = path.with_name(path.stem + ".summary.json")
    summary.write_text("{}", encoding="utf-8")
    assert status(cfg, dreamon) == "done"
    write_stripped(cfg, [dreamon])
    stripped = path.with_name(path.stem + ".stripped.summary.json")
    assert json.loads(stripped.read_text())["rouge_l"] == 1.0
    changed = RunAllConfig(results_dir=tmp_path, ckpts={"dreamon": str(tmp_path)}, options={"dreamon": {"max_len": 32}})
    assert status(changed, dreamon) == "todo"


def test_stale_stripped_summary_is_rewritten(tmp_path):
    cfg = RunAllConfig(results_dir=tmp_path, ckpts={"dreamon": str(tmp_path)})
    dreamon = next(s for s in settings(cfg) if s.method == "dreamon" and s.dataset == "rowiki")
    path = output_path(run_config(cfg, dreamon))
    path.parent.mkdir(parents=True)
    row = {"reference": " Ce faceţi?", "prediction": " ce faceti", "true_len": 4, "final_len": 3, "n_forward": 9}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    stripped = path.with_name(path.stem + ".stripped.summary.json")
    stripped.write_text('{"rouge_l": 0.5}', encoding="utf-8")
    summary = path.with_name(path.stem + ".summary.json")
    summary.write_text("{}", encoding="utf-8")
    os.utime(stripped, (0, 0))
    write_stripped(cfg, [dreamon])
    assert json.loads(stripped.read_text())["rouge_l"] == 1.0
