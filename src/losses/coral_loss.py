import torch.nn.functional as F


def coral_loss(logits, levels):
    return F.binary_cross_entropy_with_logits(logits, levels, reduction="mean")
