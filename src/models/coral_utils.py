import torch


def levels_from_labelbatch(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    labels = labels.view(-1).long()
    thresholds = torch.arange(num_classes - 1, device=labels.device).unsqueeze(0)
    levels = thresholds < labels.unsqueeze(1)
    return levels.to(torch.float32)


def coral_logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits)


def coral_probs_to_labels(probs: torch.Tensor) -> torch.Tensor:
    return (probs > 0.5).sum(dim=1).long()


def coral_logits_to_labels(logits: torch.Tensor) -> torch.Tensor:
    return coral_probs_to_labels(coral_logits_to_probs(logits))
