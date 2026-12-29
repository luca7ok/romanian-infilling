from pathlib import Path

import pytest

from src.run import RunConfig, output_path, parse_options


def test_options_are_typed():
    options = parse_options(["max_len=64", "expand_bias=-1.5", "mode=greedy"])
    assert options == {"max_len": 64, "expand_bias": -1.5, "mode": "greedy"}
    with pytest.raises(SystemExit):
        parse_options(["max_len"])


def test_output_path_follows_the_shared_layout(tmp_path):
    ckpt = tmp_path / "dreamon_rowiki" / "checkpoint-final"
    cfg = RunConfig(method="dreamon", dataset="rowiki", init_len="16", ckpt=ckpt)
    assert output_path(cfg) == Path("results/rowiki/dreamon/dreamon_rowiki_L16.jsonl")
    dev = RunConfig(method="dreamon", dataset="roc", init_len="8", ckpt=ckpt, split="dev")
    assert output_path(dev).name == "dreamon_rowiki-dev_L8.jsonl"


def test_oracle_and_custom_names():
    oracle = RunConfig(method="oracle", dataset="laroseda")
    assert output_path(oracle) == Path("results/laroseda/oracle/base_Loracle.jsonl")
    named = RunConfig(method="dreamon", dataset="roc", name="bias-1")
    assert output_path(named).name == "bias-1_L32.jsonl"


def test_limited_runs_get_their_own_name():
    small = RunConfig(method="fixed", dataset="rowiki", init_len="8", limit=100)
    assert output_path(small).name == "base-n100_L8.jsonl"
    dev = RunConfig(method="oracle", dataset="roc", split="dev", limit=5)
    assert output_path(dev).name == "base-n5-dev_Loracle.jsonl"
