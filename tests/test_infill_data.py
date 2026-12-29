import pytest
import torch

from src.infill_data import IGNORE_INDEX, InfillCollator, InfillDataset

WORDS = ["<pad>", "he", "cooked", "a", "big", "pot", "and", "ate"]


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return [WORDS.index(word) for word in text.split()]


ROW = {"id": "x", "prefix": "he", "middle": " cooked a big pot", "suffix": " and ate"}


def test_only_the_middle_is_a_target():
    item = InfillDataset([ROW], FakeTokenizer())[0]
    assert item["input_ids"].tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert item["labels"].tolist() == [IGNORE_INDEX, 2, 3, 4, 5, IGNORE_INDEX, IGNORE_INDEX]


def test_too_long_examples_are_refused():
    with pytest.raises(ValueError):
        InfillDataset([ROW], FakeTokenizer(), max_length=6)[0]


def test_padding_is_never_a_target():
    short = {"id": "y", "prefix": "he", "middle": " ate", "suffix": " and"}
    data = InfillDataset([ROW, short], FakeTokenizer())
    batch = InfillCollator(pad_id=0)([data[0], data[1]])
    assert batch["input_ids"][1].tolist() == [1, 7, 6, 0, 0, 0, 0]
    assert batch["labels"][1].tolist() == [IGNORE_INDEX, 7] + [IGNORE_INDEX] * 5
    assert batch["attention_mask"].tolist() == [[1] * 7, [1, 1, 1, 0, 0, 0, 0]]
    assert batch["input_ids"].dtype == torch.long
