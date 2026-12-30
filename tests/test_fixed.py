from types import SimpleNamespace

import pytest
import torch

from src.methods.fixed import fill, fill_batch

MASK, EOS, BOS, HE, AND, ATE, COOKED, PASTA, SOUP = range(9)
PREFIX, SUFFIX = [HE], [AND, ATE]


class FakeTokenizer:
    mask_token_id = MASK
    eos_token_id = EOS
    bos_token_id = BOS
    all_special_ids = [MASK, EOS, BOS]


class FakeModel:
    device = torch.device("cpu")

    def __init__(self, scores: dict[int, dict[int, float]]):
        self.scores = scores
        self.canvases: list[list[int]] = []

    def __call__(self, x: torch.Tensor, attention_mask: torch.Tensor):
        self.canvases.append(x[0].tolist())
        logits = torch.zeros(x.shape[0], x.shape[1], 9)
        for position, scores in self.scores.items():
            for token, score in scores.items():
                if len(PREFIX) + position < x.shape[1]:
                    logits[:, len(PREFIX) + position, token] = score
        return SimpleNamespace(logits=logits)


def test_fills_every_position_one_per_step():
    model = FakeModel({0: {COOKED: 9}, 1: {PASTA: 5}, 2: {SOUP: 7}})
    result = fill(model, FakeTokenizer(), PREFIX, SUFFIX, 3)
    assert result == {"middle_ids": [COOKED, PASTA, SOUP], "n_forward": 3, "final_len": 3}
    gaps = [canvas[1:4] for canvas in model.canvases]
    assert gaps == [[MASK] * 3, [COOKED, MASK, MASK], [COOKED, MASK, SOUP]]


def test_mask_is_never_written_and_end_tokens_are_dropped():
    model = FakeModel({0: {MASK: 9, COOKED: 4}, 1: {EOS: 8}})
    result = fill(model, FakeTokenizer(), PREFIX, SUFFIX, 2)
    assert result == {"middle_ids": [COOKED], "n_forward": 2, "final_len": 1}


def test_init_len_must_be_positive():
    with pytest.raises(ValueError):
        fill(FakeModel({}), FakeTokenizer(), PREFIX, SUFFIX, 0)


def test_a_batch_gives_the_same_answers_as_one_by_one():
    scores = {0: {COOKED: 9}, 1: {PASTA: 5}, 2: {SOUP: 7}, 3: {EOS: 6}}
    tokenizer = FakeTokenizer()
    alone = [fill(FakeModel(scores), tokenizer, PREFIX, SUFFIX, n) for n in (3, 1, 4)]
    batch = fill_batch(FakeModel(scores), tokenizer, [PREFIX] * 3, [SUFFIX, [AND], SUFFIX], [3, 1, 4])
    assert batch == alone
