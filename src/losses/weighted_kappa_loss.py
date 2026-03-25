import torch
import torch.nn.functional as F


def _build_weight_matrix(num_classes, mode, device, dtype):
    class_range = torch.arange(num_classes, device=device, dtype=dtype)
    row = class_range.unsqueeze(0)
    col = class_range.unsqueeze(1)

    if mode == "quadratic":
        weights = (row - col).pow(2)
        if num_classes > 1:
            weights = weights / float((num_classes - 1) ** 2)
    elif mode == "linear":
        weights = (row - col).abs()
        if num_classes > 1:
            weights = weights / float(num_classes - 1)
    else:
        raise ValueError(f"Unsupported weight mode: {mode}")

    return weights


def weighted_kappa_loss(logits, labels, num_classes, mode="quadratic", epsilon=1e-10, use_log_loss=True):
    if logits.ndim != 2:
        raise ValueError("Expected logits with shape [batch_size, num_classes].")

    probs = F.softmax(logits, dim=1)
    y_true = F.one_hot(labels.long(), num_classes=num_classes).to(dtype=probs.dtype)

    weight_matrix = _build_weight_matrix(num_classes, mode=mode, device=logits.device, dtype=probs.dtype)

    observed = probs.transpose(0, 1) @ y_true
    pred_hist = probs.sum(dim=0)
    true_hist = y_true.sum(dim=0)
    expected = torch.outer(pred_hist, true_hist) / logits.size(0)

    numerator = (weight_matrix * observed).sum()
    denominator = (weight_matrix * expected).sum().clamp_min(epsilon)
    ratio = numerator / denominator

    if use_log_loss:
        return torch.log(ratio.clamp_min(epsilon))
    return ratio
