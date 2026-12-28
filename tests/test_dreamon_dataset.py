import math

import pytest
import torch
from transformers import AutoTokenizer

from src.dreamon.dataset import (
    IGNORE_INDEX,
    DreamOnCollator,
    DreamOnDataset,
    NoiseConfig,
    load_expand_id,
    merge_masks,
)
from src.dreamon.loss import balance_weights, dreamon_loss

ROW = {
    "id": "x",
    "prefix": "Tom was hungry after work, so he",
    "middle": " cooked a big pot of pasta",
    "suffix": " and ate all of it.",
}


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1")


@pytest.fixture(scope="module")
def expand_id(tokenizer) -> int:
    return load_expand_id(tokenizer)


def test_merge_follows_figure_7a():
    cooked, a, big, pot, of, pasta, expand, eos = range(8)
    clean = torch.tensor([cooked, a, big, pot, of, pasta])
    masked = torch.tensor([False, True, True, True, False, True])
    merge = torch.tensor([True, False, True, True, True, True])
    targets, keep = merge_masks(clean, masked, merge, expand, eos)
    assert targets[keep].tolist() == [cooked, a, expand, of, pasta]
    assert masked[keep].tolist() == [False, True, True, False, True]


def test_eos_positions_never_merge():
    clean = torch.tensor([1, 9, 9, 9])
    everything = torch.ones(4, dtype=torch.bool)
    nothing = torch.zeros(4, dtype=torch.bool)
    targets, keep = merge_masks(clean, everything, nothing, 7, 9)
    assert keep.all() and targets.tolist() == clean.tolist()
    merge = torch.tensor([False, True, True, True])
    targets, keep = merge_masks(clean, everything, merge, 7, 9)
    assert keep.all() and targets.tolist() == clean.tolist()


def test_expand_token_is_safe(tokenizer, expand_id):
    think = tokenizer.convert_tokens_to_ids(["<think>", "</think>"])
    assert expand_id not in {
        tokenizer.mask_token_id,
        tokenizer.eos_token_id,
        tokenizer.pad_token_id,
        *think,
    }


def test_dataset_targets_are_valid(tokenizer, expand_id):
    encode = lambda key: tokenizer.encode(ROW[key], add_special_tokens=False)
    prefix, middle, suffix = encode("prefix"), encode("middle"), encode("suffix")
    mask, eos = tokenizer.mask_token_id, tokenizer.eos_token_id
    dataset = DreamOnDataset([ROW] * 400, tokenizer, expand_id, seed=0)
    seen, deletes = set(), set()
    for item in dataset:
        ids, labels = item["input_ids"].tolist(), item["labels"].tolist()
        end = len(ids) - len(suffix)
        assert ids[: len(prefix)] == prefix and ids[end:] == suffix
        assert 0 < item["t"] <= 1 and len(ids) == len(labels) <= 256
        assert [x == mask for x in ids] == [y != IGNORE_INDEX for y in labels]
        targets = [y for y in labels if y != IGNORE_INDEX]
        assert set(targets) <= {expand_id, eos, *middle}
        n_deleted = targets.count(eos)
        assert n_deleted == 0 or targets[-n_deleted:] == [eos] * n_deleted
        gap = [y if x == mask else x for x, y in zip(ids, labels)][len(prefix) : end]
        words = iter(middle)
        assert all(w in words for w in gap if w not in (expand_id, eos))
        if expand_id not in gap:
            assert gap[: len(middle)] == middle
            assert item["clean_len"] == len(gap)
            deletes.add(n_deleted)
        else:
            assert len(gap) < item["clean_len"]
        seen.update(targets)
    assert {expand_id, eos} <= seen
    assert max(deletes) > 50 and max(deletes) <= 64


def test_deletions_are_capped_by_max_length(tokenizer, expand_id):
    length = sum(
        len(tokenizer.encode(ROW[k], add_special_tokens=False))
        for k in ("prefix", "middle", "suffix")
    )
    cfg = NoiseConfig(max_length=length + 3)
    items = list(DreamOnDataset([ROW] * 100, tokenizer, expand_id, cfg, seed=1))
    assert {int(i["clean_len"]) for i in items} == {6, 7, 8, 9}
    with pytest.raises(ValueError):
        DreamOnDataset([ROW], tokenizer, expand_id, NoiseConfig(length - 1))[0]


def test_no_delete_prob_controls_deletions(tokenizer, expand_id):
    never = NoiseConfig(no_delete_prob=1.0)
    items = list(DreamOnDataset([ROW] * 50, tokenizer, expand_id, never, seed=1))
    assert {int(i["clean_len"]) for i in items} == {6}
    small = NoiseConfig(max_delete=2, no_delete_prob=0.5)
    items = list(DreamOnDataset([ROW] * 400, tokenizer, expand_id, small, seed=1))
    counts = [int(i["clean_len"]) - 6 for i in items]
    assert set(counts) == {0, 1, 2}
    assert 0.55 < counts.count(0) / len(counts) < 0.8


def test_random_merge_can_shrink_the_gap_a_lot(tokenizer, expand_id):
    long_row = dict(ROW, middle=" " + " ".join(["cooked a big pot of pasta"] * 5))
    middle_len = len(tokenizer.encode(long_row["middle"], add_special_tokens=False))
    sizes = {}
    for random_merge in (False, True):
        cfg = NoiseConfig(
            no_delete_prob=1.0, merge_prob=0.85, static_prob=1.0, random_merge=random_merge
        )
        items = DreamOnDataset([long_row] * 300, tokenizer, expand_id, cfg, seed=2)
        sizes[random_merge] = [
            int((item["labels"] != IGNORE_INDEX).sum()) for item in items
        ]
    assert min(sizes[True]) < middle_len / 4
    assert max(sizes[True]) > middle_len / 2
    assert sum(sizes[True]) > sum(sizes[False])


def test_one_direction_never_mixes_expand_and_delete(tokenizer, expand_id):
    cfg = NoiseConfig(
        no_delete_prob=0.5, merge_prob=0.85, static_prob=1.0, one_direction=True
    )
    items = list(DreamOnDataset([ROW] * 300, tokenizer, expand_id, cfg, seed=4))
    kinds = set()
    for item in items:
        labels = item["labels"].tolist()
        expands, deletes = expand_id in labels, tokenizer.eos_token_id in labels
        assert not (expands and deletes)
        kinds.add((expands, deletes))
    assert {(True, False), (False, True)} <= kinds


def test_seeded_dataset_is_repeatable(tokenizer, expand_id):
    fixed = DreamOnDataset([ROW], tokenizer, expand_id, seed=3)
    assert fixed[0]["input_ids"].tolist() == fixed[0]["input_ids"].tolist()
    fresh = DreamOnDataset([ROW], tokenizer, expand_id)
    assert len({float(fresh[0]["t"]) for _ in range(5)}) == 5


def test_all_deletions_weigh_as_much_as_one_token():
    eos, no = 9, IGNORE_INDEX
    labels = torch.tensor([[no, 1, 2, eos, eos, eos, eos], [no, 1, 2, 3, no, no, no]])
    weights = balance_weights(labels, eos)
    ordinary = weights[0, 1]
    assert ordinary == pytest.approx(6 / 3)
    assert weights[0, 3:].sum() == pytest.approx(ordinary.item())
    assert weights[0].sum() == pytest.approx(6)
    assert weights[1].tolist() == [0, 1, 1, 1, 0, 0, 0]


def test_dataset_deletions_weigh_as_much_as_one_token(tokenizer, expand_id):
    eos = tokenizer.eos_token_id
    items = list(DreamOnDataset([ROW] * 64, tokenizer, expand_id, seed=5))
    batch = DreamOnCollator(tokenizer.pad_token_id)(items)
    weights = balance_weights(batch["labels"], eos)
    checked = 0
    for w, y in zip(weights, batch["labels"]):
        ordinary = w[(y != IGNORE_INDEX) & (y != eos)]
        if (y == eos).any() and len(ordinary):
            assert w[y == eos].sum() == pytest.approx(ordinary[0].item(), rel=1e-4)
            checked += 1
    assert checked > 30
    assert batch["attention_mask"].sum(1).tolist() == [len(i["input_ids"]) for i in items]


def test_loss_matches_hand_computed_value():
    labels = torch.tensor([[IGNORE_INDEX, 1, 9, 9], [2, IGNORE_INDEX, 3, IGNORE_INDEX]])
    nll = torch.tensor([[5.0, 2.0, 1.0, 3.0], [1.0, 7.0, 4.0, 7.0]])
    t, clean_len = torch.tensor([0.5, 0.25]), torch.tensor([4, 6])
    first = (3 / 2) * (2.0 + (1.0 + 3.0) / 2)
    second = 1.0 + 4.0
    inverse = dreamon_loss(nll, labels, t, clean_len, 9)
    assert inverse == pytest.approx((first / 0.5 + second / 0.25) / 10)
    linear = dreamon_loss(nll, labels, t, clean_len, 9, "linear")
    assert linear == pytest.approx((first * 0.5 + second * 0.75) / 10)
    empty = torch.full((1, 4), IGNORE_INDEX)
    assert math.isclose(dreamon_loss(nll[:1], empty, t[:1], clean_len[:1], 9), 0)
