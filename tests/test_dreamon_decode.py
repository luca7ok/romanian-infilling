from types import SimpleNamespace

import pytest
import torch

from src.methods.dreamon import fill, sample_token

VOCAB = ["[mask]", "[eos]", "[expand]", "cooked", "a", "big", "pot", "of", "pasta"]
VOCAB += ["he", "and", "ate"]
MASK, EOS, EXPAND, COOKED, A, BIG, POT, OF, PASTA, HE, AND, ATE = range(len(VOCAB))
PREFIX, SUFFIX = [HE], [AND, ATE]
MIDDLE = [COOKED, A, BIG, POT, OF, PASTA]


class FakeTokenizer:
    mask_token_id = MASK
    eos_token_id = EOS

    def decode(self, ids: list[int]) -> str:
        return " ".join(VOCAB[i] for i in ids)


class FakeModel:
    device = "cpu"

    def __init__(self, script: list[dict[int, dict[int, float]]], repeat: bool = False):
        self.script = script
        self.repeat = repeat
        self.gaps: list[list[int]] = []

    def __call__(self, input_ids: torch.Tensor, logits_to_keep: torch.Tensor):
        canvas = input_ids[0].tolist()
        assert canvas[: len(PREFIX)] == PREFIX and canvas[-len(SUFFIX) :] == SUFFIX
        step = self.script[0 if self.repeat else len(self.gaps)]
        self.gaps.append(canvas[len(PREFIX) : -len(SUFFIX)])
        logits = torch.zeros(1, len(canvas), len(VOCAB))
        for position, scores in step.items():
            if position >= len(self.gaps[-1]):
                continue
            for token, score in scores.items():
                logits[0, len(PREFIX) + position, token] = score
        return SimpleNamespace(logits=logits[:, logits_to_keep])


def run(model: FakeModel, init_len: int, **cfg) -> dict:
    return fill(
        model, FakeTokenizer(), PREFIX, SUFFIX, init_len, expand_id=EXPAND, **cfg
    )


def test_canvas_grows_from_3_to_6(capsys):
    model = FakeModel(
        [
            {0: {COOKED: 9}, 1: {EXPAND: 5}},
            {1: {EXPAND: 9}},
            {1: {A: 9}},
            {3: {PASTA: 9}},
            {2: {EXPAND: 9}},
            {2: {BIG: 9}},
            {3: {EXPAND: 9}},
            {3: {POT: 9}},
            {4: {OF: 9}},
        ]
    )
    result = run(model, 3, trace=True)
    assert result == {"middle_ids": MIDDLE, "n_forward": 9, "final_len": 6}
    assert [len(gap) for gap in model.gaps] == [3, 3, 4, 4, 4, 5, 5, 6, 6]
    trace = capsys.readouterr().out.splitlines()
    assert len(trace) == 10
    assert trace[0].split() == ["0", "[M]", "[M]", "[M]", "3"]
    assert trace[2].split() == ["2", "[cooked]", "[exp]", "[M]", "3->4", "expand"]


def test_canvas_shrinks_from_9_to_6():
    script = [{i: {token: 9}} for i, token in enumerate(MIDDLE)] + [{6: {EOS: 9}}]
    model = FakeModel(script)
    result = run(model, 9)
    assert result == {"middle_ids": MIDDLE, "n_forward": 7, "final_len": 6}
    assert {len(gap) for gap in model.gaps} == {9}


def test_delete_keeps_words_and_earlier_masks():
    model = FakeModel([{3: {PASTA: 9}}, {1: {EOS: 9}}, {0: {COOKED: 9}}])
    result = run(model, 5)
    assert model.gaps[2] == [MASK, PASTA]
    assert result["middle_ids"] == [COOKED, PASTA]


def test_deleting_everything_gives_an_empty_middle():
    result = run(FakeModel([{0: {EOS: 9}}]), 4)
    assert result == {"middle_ids": [], "n_forward": 1, "final_len": 0}


def test_expand_is_forbidden_at_max_len():
    always_expand = {i: {EXPAND: 9, A: 5} for i in range(8)}
    result = run(FakeModel([always_expand], repeat=True), 2, max_len=4)
    assert result == {"middle_ids": [A] * 4, "n_forward": 6, "final_len": 4}
    result = run(FakeModel([always_expand], repeat=True), 6, max_len=4)
    assert result == {"middle_ids": [A] * 6, "n_forward": 6, "final_len": 6}


def test_expand_bias_can_stop_expansion():
    script = {i: {EXPAND: 6, A: 5} for i in range(4)}
    assert run(FakeModel([script], repeat=True), 1, max_len=3)["final_len"] == 3
    result = run(FakeModel([script], repeat=True), 1, max_len=3, expand_bias=-2.0)
    assert result == {"middle_ids": [A], "n_forward": 1, "final_len": 1}


def test_delete_bias_can_stop_deletion():
    script = {i: {EOS: 6, A: 5} for i in range(4)}
    assert run(FakeModel([script], repeat=True), 3)["final_len"] == 0
    result = run(FakeModel([script], repeat=True), 3, delete_bias=-2.0)
    assert result == {"middle_ids": [A] * 3, "n_forward": 3, "final_len": 3}


def test_expand_delete_cycle_terminates():
    script = {0: {EXPAND: 5, A: 1}, 1: {EOS: 9}}
    result = run(FakeModel([script], repeat=True), 1, max_len=5)
    assert result == {"middle_ids": [A], "n_forward": 11, "final_len": 1}


def test_mask_token_is_never_written():
    result = run(FakeModel([{0: {MASK: 20, BIG: 5}}]), 1)
    assert result["middle_ids"] == [BIG]


def test_sampling_respects_temperature_and_top_p():
    torch.manual_seed(0)
    logits = torch.tensor([0.5, 0.3, 0.15, 0.05]).log()
    draws = lambda **cfg: {sample_token(logits, **cfg) for _ in range(300)}
    assert draws(temperature=0.0, top_p=1.0) == {0}
    assert draws(temperature=1.0, top_p=1.0) == {0, 1, 2, 3}
    assert draws(temperature=1.0, top_p=0.7) == {0, 1}
    assert draws(temperature=1.0, top_p=0.1) == {0}


def test_invalid_settings_are_rejected():
    for init_len, cfg in ((0, {}), (3, {"top_p": 0.0}), (3, {"temperature": -1.0})):
        with pytest.raises(ValueError):
            run(FakeModel([]), init_len, **cfg)
