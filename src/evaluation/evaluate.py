import argparse

import torch

from config import BACKBONE_NAME, BATCH_SIZE, IMAGE_SIZE, NUM_CLASSES, NUM_WORKERS
from paths import DR_TEST_CSV, DR_TRAIN_CSV, DR_VAL_CSV, FIGURES_DIR, METRICS_DIR, PREDICTIONS_DIR, ensure_project_dirs
from src.data.ordinal_dataset import build_dataloader
from src.data.transforms import get_eval_transforms
from src.evaluation.confusion_analysis import compute_confusion_matrix, plot_confusion_matrix
from src.evaluation.error_distance import distance_distribution, plot_error_distance_histogram
from src.evaluation.metrics import compute_all_metrics
from src.models.ce_model import CEModel
from src.models.coral_model import CORALModel
from src.models.mse_model import MSEModel
from src.training.engine import predict
from src.utils.device import get_device
from src.utils.io import save_csv, save_json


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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a trained model checkpoint.")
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


def evaluate_model(model, loader, device, model_type, num_classes, save_prefix):
    pred_df = predict(model, loader, device, model_type, num_classes)
    metrics = compute_all_metrics(pred_df["y_true"], pred_df["y_pred"])
    metrics.update(distance_distribution(pred_df["y_true"], pred_df["y_pred"]))

    prediction_path = PREDICTIONS_DIR / f"{save_prefix}_predictions.csv"
    metrics_path = METRICS_DIR / f"{save_prefix}_metrics.json"
    confusion_path = FIGURES_DIR / f"{save_prefix}_confusion_matrix.png"
    distance_path = FIGURES_DIR / f"{save_prefix}_error_distances.png"

    save_csv(pred_df, prediction_path)
    save_json(metrics, metrics_path)

    cm = compute_confusion_matrix(pred_df["y_true"], pred_df["y_pred"], num_classes=num_classes)
    plot_confusion_matrix(cm, class_names=[str(i) for i in range(num_classes)], save_path=confusion_path)
    plot_error_distance_histogram(pred_df["y_true"], pred_df["y_pred"], save_path=distance_path)

    return metrics, pred_df


def main(argv=None):
    ensure_project_dirs()
    args = parse_args(argv)
    device = get_device()

    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model = _build_model(args.model_type, checkpoint, args.backbone_name, args.num_classes).to(device)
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

    save_prefix = args.output_prefix or f"{args.model_type}_{args.split}"
    metrics, _ = evaluate_model(
        model=model,
        loader=loader,
        device=device,
        model_type=args.model_type,
        num_classes=checkpoint.get("num_classes", args.num_classes),
        save_prefix=save_prefix,
    )

    print(f"Checkpoint: {args.checkpoint_path}")
    print(f"Split: {args.split}")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
