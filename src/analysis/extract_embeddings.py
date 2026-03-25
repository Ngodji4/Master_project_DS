import argparse

import numpy as np
import pandas as pd
import torch

from config import BACKBONE_NAME, BATCH_SIZE, IMAGE_SIZE, NUM_CLASSES, NUM_WORKERS
from paths import DR_TEST_CSV, DR_TRAIN_CSV, DR_VAL_CSV, EMBEDDINGS_DIR, ensure_project_dirs
from src.data.ordinal_dataset import build_dataloader
from src.data.transforms import get_eval_transforms
from src.evaluation.prediction_utils import ce_logits_to_preds, coral_logits_to_preds, mse_output_to_preds
from src.models.ce_model import CEModel
from src.models.coral_model import CORALModel
from src.models.mse_model import MSEModel
from src.utils.device import get_device
from src.utils.io import save_csv


def _resolve_split_path(split: str):
    split_map = {
        "train": DR_TRAIN_CSV,
        "val": DR_VAL_CSV,
        "test": DR_TEST_CSV,
    }
    return split_map[split]


def _build_model(model_type: str, checkpoint: dict, backbone_name: str, num_classes: int):
    checkpoint_backbone = checkpoint.get("backbone_name", backbone_name)
    checkpoint_num_classes = checkpoint.get("num_classes", num_classes)

    if model_type in {"ce", "cdw_ce", "weighted_kappa"}:
        return CEModel(checkpoint_backbone, checkpoint_num_classes, pretrained=False)
    if model_type == "mse":
        return MSEModel(checkpoint_backbone, pretrained=False)
    if model_type == "coral":
        return CORALModel(checkpoint_backbone, checkpoint_num_classes, pretrained=False)
    raise ValueError(f"Unknown model_type: {model_type}")


def extract_embeddings(model, loader, device, model_type, num_classes):
    model.eval()
    all_embeddings = []
    all_labels = []
    all_preds = []
    all_paths = []

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].detach().cpu().numpy()
            paths = list(batch["path"])

            embeddings = model.extract_features(images).detach().cpu().numpy()
            if model_type in {"ce", "cdw_ce", "weighted_kappa"}:
                preds = ce_logits_to_preds(model(images)).detach().cpu().numpy()
            elif model_type == "mse":
                preds = mse_output_to_preds(model(images), num_classes=num_classes).detach().cpu().numpy()
            elif model_type == "coral":
                preds = coral_logits_to_preds(model(images)).detach().cpu().numpy()
            else:
                raise ValueError(f"Unknown model_type: {model_type}")

            all_embeddings.append(embeddings)
            all_labels.append(labels)
            all_preds.append(preds)
            all_paths.extend(paths)

    return {
        "embeddings": np.concatenate(all_embeddings, axis=0),
        "labels": np.concatenate(all_labels, axis=0),
        "preds": np.concatenate(all_preds, axis=0),
        "paths": np.asarray(all_paths),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Extract penultimate-layer embeddings.")
    parser.add_argument("--model-type", required=True, choices=["ce", "cdw_ce", "weighted_kappa", "mse", "coral"])
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--csv-path", default=None)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--backbone-name", default=BACKBONE_NAME)
    parser.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    parser.add_argument("--output-prefix", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    ensure_project_dirs()
    args = parse_args(argv)
    device = get_device()

    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    num_classes = checkpoint.get("num_classes", args.num_classes)
    model = _build_model(args.model_type, checkpoint, args.backbone_name, num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    csv_path = args.csv_path or _resolve_split_path(args.split)
    loader = build_dataloader(
        csv_path,
        transform=get_eval_transforms(args.image_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    bundle = extract_embeddings(model, loader, device, args.model_type, num_classes=num_classes)
    prefix = args.output_prefix or f"{args.model_type}_{args.split}"

    np.save(EMBEDDINGS_DIR / f"{prefix}_embeddings.npy", bundle["embeddings"])
    np.save(EMBEDDINGS_DIR / f"{prefix}_labels.npy", bundle["labels"])
    np.save(EMBEDDINGS_DIR / f"{prefix}_preds.npy", bundle["preds"])
    save_csv(pd.DataFrame({"path": bundle["paths"]}), EMBEDDINGS_DIR / f"{prefix}_paths.csv")

    print(f"Saved embeddings for {prefix} to {EMBEDDINGS_DIR}")


if __name__ == "__main__":
    main()
