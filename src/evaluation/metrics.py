import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, mean_absolute_error


def _to_numpy(values):
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy()
    return np.asarray(values)


def compute_accuracy(y_true, y_pred):
    return accuracy_score(_to_numpy(y_true), _to_numpy(y_pred))


def compute_macro_f1(y_true, y_pred):
    return f1_score(_to_numpy(y_true), _to_numpy(y_pred), average="macro", zero_division=0)


def compute_mae(y_true, y_pred):
    return mean_absolute_error(_to_numpy(y_true), _to_numpy(y_pred))


def compute_qwk(y_true, y_pred):
    return cohen_kappa_score(_to_numpy(y_true), _to_numpy(y_pred), weights="quadratic")


def compute_all_metrics(y_true, y_pred):
    return {
        "accuracy": float(compute_accuracy(y_true, y_pred)),
        "macro_f1": float(compute_macro_f1(y_true, y_pred)),
        "mae": float(compute_mae(y_true, y_pred)),
        "qwk": float(compute_qwk(y_true, y_pred)),
    }
