import torch
import torch.nn.functional as F


def cdw_ce_loss(logits, labels, alpha=2.0, margin=0.0, eps=1e-10):
    if logits.ndim != 2:
        raise ValueError("Expected logits with shape [batch_size, num_classes].")

    probs = F.softmax(logits, dim=1)
    if margin > 0:
        probs = torch.clamp(probs + margin, min=eps, max=1.0 - eps)
    else:
        probs = torch.clamp(probs, min=eps, max=1.0 - eps)

    class_indices = torch.arange(logits.size(1), device=logits.device, dtype=probs.dtype).unsqueeze(0)
    target_indices = labels.view(-1, 1).to(dtype=probs.dtype)
    distances = torch.abs(class_indices - target_indices).pow(alpha)

    penalties = -torch.log1p(-probs) * distances
    return penalties.sum(dim=1).mean()
