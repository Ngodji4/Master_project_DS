from pathlib import Path

import pandas as pd
import torch

from src.utils.io import ensure_dir, save_csv


def save_checkpoint(model, optimizer, epoch, best_metric, path, extra=None):
    checkpoint_path = Path(path)
    ensure_dir(checkpoint_path.parent)

    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "best_metric": best_metric,
    }
    if extra:
        payload.update(extra)

    torch.save(payload, checkpoint_path)


def load_checkpoint(model, optimizer, path, device):
    checkpoint = torch.load(Path(path), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return model, optimizer, checkpoint


def save_training_history(history, path):
    history_df = pd.DataFrame(history)
    save_csv(history_df, path)
