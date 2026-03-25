import pandas as pd
import torch
from tqdm.auto import tqdm

from src.evaluation.metrics import compute_all_metrics
from src.evaluation.prediction_utils import ce_logits_to_preds, coral_logits_to_preds, mse_output_to_preds
from src.models.coral_utils import levels_from_labelbatch

CLASSIFIER_MODEL_TYPES = {"ce", "cdw_ce", "weighted_kappa"}


def _forward_step(model, batch, criterion, device, model_type, num_classes):
    images = batch["image"].to(device)
    labels = batch["label"].to(device)

    if model_type in CLASSIFIER_MODEL_TYPES:
        logits = model(images)
        loss = criterion(logits, labels)
        preds = ce_logits_to_preds(logits)
    elif model_type == "mse":
        outputs = model(images)
        loss = criterion(outputs, labels.float())
        preds = mse_output_to_preds(outputs, num_classes)
    elif model_type == "coral":
        logits = model(images)
        levels = levels_from_labelbatch(labels, num_classes=num_classes).to(device)
        loss = criterion(logits, levels)
        preds = coral_logits_to_preds(logits)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return loss, preds, labels


def train_one_epoch(model, loader, optimizer, criterion, device, model_type, num_classes):
    model.train()
    running_loss = 0.0
    num_examples = 0
    all_preds = []
    all_labels = []

    for batch in tqdm(loader, desc=f"train:{model_type}", leave=False):
        optimizer.zero_grad()
        loss, preds, labels = _forward_step(model, batch, criterion, device, model_type, num_classes)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        num_examples += batch_size
        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    epoch_loss = running_loss / max(num_examples, 1)
    metrics = compute_all_metrics(all_labels, all_preds)
    return epoch_loss, metrics


def validate_one_epoch(model, loader, criterion, device, model_type, num_classes):
    model.eval()
    running_loss = 0.0
    num_examples = 0
    all_preds = []
    all_labels = []

    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"val:{model_type}", leave=False):
            loss, preds, labels = _forward_step(model, batch, criterion, device, model_type, num_classes)

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            num_examples += batch_size
            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(labels.detach().cpu().tolist())

    epoch_loss = running_loss / max(num_examples, 1)
    metrics = compute_all_metrics(all_labels, all_preds)
    return epoch_loss, metrics


def predict(model, loader, device, model_type, num_classes):
    model.eval()
    rows = []

    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"predict:{model_type}", leave=False):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            scores = batch["score"].detach().cpu().tolist()
            paths = list(batch["path"])

            if model_type in CLASSIFIER_MODEL_TYPES:
                preds = ce_logits_to_preds(model(images))
            elif model_type == "mse":
                preds = mse_output_to_preds(model(images), num_classes)
            elif model_type == "coral":
                preds = coral_logits_to_preds(model(images))
            else:
                raise ValueError(f"Unknown model_type: {model_type}")

            preds_list = preds.detach().cpu().tolist()
            labels_list = labels.detach().cpu().tolist()
            for y_true, y_pred, score, path in zip(labels_list, preds_list, scores, paths):
                rows.append(
                    {
                        "y_true": int(y_true),
                        "y_pred": int(y_pred),
                        "score": float(score),
                        "path": path,
                    }
                )

    return pd.DataFrame(rows)
