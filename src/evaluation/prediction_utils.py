import torch

from src.models.coral_utils import coral_logits_to_labels


def ce_logits_to_preds(logits: torch.Tensor) -> torch.Tensor:
    return torch.argmax(logits, dim=1)


def mse_output_to_preds(pred_scalar: torch.Tensor, num_classes: int) -> torch.Tensor:
    preds = torch.round(pred_scalar)
    preds = torch.clamp(preds, min=0, max=num_classes - 1)
    return preds.long()


def coral_logits_to_preds(logits: torch.Tensor) -> torch.Tensor:
    return coral_logits_to_labels(logits)
