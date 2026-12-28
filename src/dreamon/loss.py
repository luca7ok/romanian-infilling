import torch

from src.dreamon.dataset import IGNORE_INDEX


def balance_weights(labels: torch.Tensor, eos_id: int) -> torch.Tensor:
    masked = labels != IGNORE_INDEX
    deleted = labels == eos_id
    n_masked = masked.sum(-1, keepdim=True).float()
    n_deleted = deleted.sum(-1, keepdim=True).float()
    scale = torch.where(n_deleted > 0, n_masked / (n_masked - n_deleted + 1), 1.0)
    per_position = torch.where(deleted, 1 / n_deleted.clamp_min(1), 1.0)
    return scale * per_position * masked


def time_weights(t: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "inverse":
        return 1 / t
    if kind == "linear":
        return 1 - t
    raise ValueError(f"unknown time weight {kind!r}")


def dreamon_loss(
    nll: torch.Tensor,
    labels: torch.Tensor,
    t: torch.Tensor,
    clean_len: torch.Tensor,
    eos_id: int,
    time_weight: str = "inverse",
) -> torch.Tensor:
    weights = balance_weights(labels, eos_id) * time_weights(t, time_weight)[:, None]
    return (weights * nll).sum() / clean_len.sum().clamp_min(1)
