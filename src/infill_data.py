from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

IGNORE_INDEX = -100


class InfillDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 192,
    ):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        prefix, middle, suffix = (
            self.tokenizer.encode(row[key], add_special_tokens=False)
            for key in ("prefix", "middle", "suffix")
        )
        input_ids = prefix + middle + suffix
        if len(input_ids) > self.max_length:
            raise ValueError(
                f"{row['id']} has {len(input_ids)} tokens, more than {self.max_length}"
            )
        labels = [IGNORE_INDEX] * len(prefix) + middle + [IGNORE_INDEX] * len(suffix)
        return {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels)}


@dataclass
class InfillCollator:
    pad_id: int

    def __call__(self, items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        ids = [item["input_ids"] for item in items]
        return {
            "input_ids": pad_sequence(ids, True, self.pad_id),
            "labels": pad_sequence([item["labels"] for item in items], True, IGNORE_INDEX),
            "attention_mask": pad_sequence([torch.ones_like(x) for x in ids], True, 0),
        }
