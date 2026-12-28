import torch
import torch.nn.functional as F
from dllm.core.trainers import MDLMTrainer

from src.dreamon.dataset import IGNORE_INDEX
from src.dreamon.loss import dreamon_loss

KINDS = ("word", "expand", "delete")


class DreamOnTrainer(MDLMTrainer):
    def __init__(self, *args, expand_id: int, time_weight: str = "inverse", **kwargs):
        super().__init__(*args, **kwargs)
        self.remove_callback(self.meter)
        self.model_accepts_loss_kwargs = False
        self.expand_id = expand_id
        self.time_weight = time_weight
        self.eval_stats: dict[str, torch.Tensor] = {}

    def compute_loss(self, model, inputs, return_outputs: bool = False, **kwargs):
        labels = inputs["labels"]
        eos_id = self.processing_class.eos_token_id
        columns = (labels != IGNORE_INDEX).any(0)
        columns[0] = True
        columns = columns.nonzero().squeeze(-1)
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            logits_to_keep=columns,
            use_cache=False,
        )
        labels = labels[:, columns]
        masked = labels != IGNORE_INDEX
        logits = outputs.logits[masked].float()
        targets = labels[masked]
        nll = torch.zeros(labels.shape, device=logits.device)
        nll[masked] = F.cross_entropy(logits, targets, reduction="none")
        loss = dreamon_loss(
            nll, labels, inputs["t"], inputs["clean_len"], eos_id, self.time_weight
        )
        if not model.training:
            self._update_stats(logits.detach(), targets, nll[masked].detach(), eos_id)
        return (loss, outputs) if return_outputs else loss

    def _update_stats(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        nll: torch.Tensor,
        eos_id: int,
    ) -> None:
        predicted = logits.argmax(-1)

        def kinds(ids: torch.Tensor) -> dict[str, torch.Tensor]:
            expand, delete = ids == self.expand_id, ids == eos_id
            return {"word": ~(expand | delete), "expand": expand, "delete": delete}

        target_kinds, predicted_kinds = kinds(targets), kinds(predicted)
        for kind in KINDS:
            wanted = target_kinds[kind]
            update = torch.stack(
                [
                    wanted.sum(),
                    predicted_kinds[kind].sum(),
                    (wanted & (predicted == targets)).sum(),
                    nll[wanted].sum(),
                ]
            ).double()
            self.eval_stats[kind] = self.eval_stats.get(kind, 0) + update

    def evaluate(self, *args, **kwargs) -> dict[str, float]:
        self.eval_stats = {}
        metrics = super().evaluate(*args, **kwargs)
        extra = {}
        for kind, values in self.eval_stats.items():
            targets, predicted, correct, nll = values.tolist()
            extra[f"eval_{kind}_targets"] = targets
            extra[f"eval_{kind}_predicted"] = predicted
            extra[f"eval_{kind}_recall"] = correct / max(targets, 1)
            extra[f"eval_{kind}_nll"] = nll / max(targets, 1)
        self.log(extra)
        return metrics | extra
