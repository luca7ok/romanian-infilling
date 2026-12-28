# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

IGNORE_INDEX = -100
DEFAULT_CONFIG = Path(__file__).parents[2] / "configs" / "dreamon.json"


@dataclass
class NoiseConfig:
    max_length: int = 256
    max_delete: int = 64
    no_delete_prob: float = 0.0
    merge_prob: float = 0.5
    random_merge: bool = False
    one_direction: bool = False
    static_prob: float = 0.4
    time_epsilon: float = 1e-3


def load_expand_id(
    tokenizer: PreTrainedTokenizerBase, path: Path = DEFAULT_CONFIG
) -> int:
    token = json.loads(path.read_text(encoding="utf-8"))["expand_token"]
    expand_id = tokenizer.get_vocab().get(token)
    if expand_id is None:
        raise ValueError(f"{token!r} is not in the tokenizer")
    reserved = {
        tokenizer.mask_token_id,
        tokenizer.eos_token_id,
        tokenizer.pad_token_id,
        *tokenizer.convert_tokens_to_ids(["<think>", "</think>"]),
    }
    if expand_id in reserved:
        raise ValueError(f"{token!r} is reserved and cannot be the [expand] token")
    return expand_id


def merge_masks(
    clean: torch.Tensor,
    masked: torch.Tensor,
    merge: torch.Tensor,
    expand_id: int,
    eos_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    targets = clean.clone()
    keep = torch.ones_like(masked)
    for i in range(len(clean) - 1):
        if clean[i] == eos_id:
            break
        if masked[i] and masked[i + 1] and merge[i]:
            targets[i] = expand_id
            keep[i + 1] = False
    return targets, keep


def noise_middle(
    middle: torch.Tensor,
    n_delete: int,
    cfg: NoiseConfig,
    mask_id: int,
    eos_id: int,
    expand_id: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    clean = torch.cat([middle, middle.new_full((n_delete,), eos_id)])
    eps = cfg.time_epsilon
    t = eps + (1 - eps) * torch.rand(1, generator=generator).item()
    drawn = torch.rand(len(clean), generator=generator) < t
    masked = drawn | (clean == eos_id)

    merge_prob = cfg.merge_prob
    if cfg.random_merge:
        most = 1 / (1 - merge_prob) - 1
        merge_prob = 1 - 1 / (1 + most * torch.rand(1, generator=generator).item())
    if torch.rand(1, generator=generator).item() >= cfg.static_prob:
        merge_prob *= 1 - drawn.float().mean().item()
    if cfg.one_direction and n_delete > 0:
        merge_prob = 0.0
    merge = torch.rand(len(clean), generator=generator) < merge_prob
    targets, keep = merge_masks(clean, masked, merge, expand_id, eos_id)

    input_ids = torch.where(masked, mask_id, clean)[keep]
    labels = torch.where(masked, targets, IGNORE_INDEX)[keep]
    return input_ids, labels, t


class DreamOnDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        tokenizer: PreTrainedTokenizerBase,
        expand_id: int,
        cfg: NoiseConfig | None = None,
        seed: int | None = None,
    ):
        self.rows = rows
        self.tokenizer = tokenizer
        self.expand_id = expand_id
        self.cfg = cfg or NoiseConfig()
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        generator = None
        if self.seed is not None:
            generator = torch.Generator().manual_seed(self.seed * 1_000_003 + index)
        row = self.rows[index]
        prefix, middle, suffix = (
            torch.tensor(
                self.tokenizer.encode(row[key], add_special_tokens=False),
                dtype=torch.long,
            )
            for key in ("prefix", "middle", "suffix")
        )
        room = self.cfg.max_length - len(prefix) - len(middle) - len(suffix)
        if room < 0:
            raise ValueError(f"{row['id']} is longer than {self.cfg.max_length} tokens")
        high = min(self.cfg.max_delete, room) + 1
        n_delete = int(torch.randint(high, (1,), generator=generator))
        no_delete = self.cfg.no_delete_prob
        if no_delete > 0 and torch.rand(1, generator=generator).item() < no_delete:
            n_delete = 0
        gap_ids, gap_labels, t = noise_middle(
            middle,
            n_delete,
            self.cfg,
            self.tokenizer.mask_token_id,
            self.tokenizer.eos_token_id,
            self.expand_id,
            generator,
        )
        return {
            "input_ids": torch.cat([prefix, gap_ids, suffix]),
            "labels": torch.cat(
                [
                    torch.full_like(prefix, IGNORE_INDEX),
                    gap_labels,
                    torch.full_like(suffix, IGNORE_INDEX),
                ]
            ),
            "t": torch.tensor(t),
            "clean_len": torch.tensor(len(middle) + n_delete),
        }


@dataclass
class DreamOnCollator:
    pad_id: int

    def __call__(self, items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        ids = [item["input_ids"] for item in items]
        labels = [item["labels"] for item in items]
        ones = [torch.ones_like(x) for x in ids]
        return {
            "input_ids": pad_sequence(ids, True, self.pad_id),
            "labels": pad_sequence(labels, True, IGNORE_INDEX),
            "attention_mask": pad_sequence(ones, True, 0),
            "t": torch.stack([item["t"] for item in items]),
            "clean_len": torch.stack([item["clean_len"] for item in items]),
        }
