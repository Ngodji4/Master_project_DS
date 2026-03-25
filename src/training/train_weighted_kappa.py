import argparse
from functools import partial

from config import (
    BACKBONE_NAME,
    BATCH_SIZE,
    IMAGE_SIZE,
    LEARNING_RATE,
    NUM_CLASSES,
    NUM_EPOCHS,
    NUM_WORKERS,
    PATIENCE,
    PRETRAINED,
    QWK_EPSILON,
    QWK_MODE,
    QWK_USE_LOG_LOSS,
    SEED,
    WEIGHT_DECAY,
)
from paths import CHECKPOINTS_DIR, DR_TRAIN_CSV, DR_VAL_CSV, LOGS_DIR, METRICS_DIR, ensure_project_dirs
from src.data.ordinal_dataset import build_dataloader
from src.data.transforms import get_eval_transforms, get_train_transforms
from src.losses.weighted_kappa_loss import weighted_kappa_loss
from src.models.ce_model import CEModel
from src.training.checkpoint_utils import save_checkpoint, save_training_history
from src.training.engine import train_one_epoch, validate_one_epoch
from src.training.optimizer_utils import get_optimizer
from src.utils.device import get_device
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a classifier with differentiable weighted kappa loss.")
    parser.add_argument("--train-csv", default=str(DR_TRAIN_CSV))
    parser.add_argument("--val-csv", default=str(DR_VAL_CSV))
    parser.add_argument("--run-name", default="weighted_kappa")
    parser.add_argument("--backbone-name", default=BACKBONE_NAME)
    parser.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--qwk-mode", default=QWK_MODE, choices=["quadratic", "linear"])
    parser.add_argument("--qwk-epsilon", type=float, default=QWK_EPSILON)
    parser.add_argument("--use-log-loss", dest="use_log_loss", action="store_true")
    parser.add_argument("--no-log-loss", dest="use_log_loss", action="store_false")
    parser.add_argument("--pretrained", dest="pretrained", action="store_true")
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.set_defaults(pretrained=PRETRAINED, use_log_loss=QWK_USE_LOG_LOSS)
    return parser.parse_args(argv)


def main(argv=None):
    ensure_project_dirs()
    args = parse_args(argv)
    set_seed(SEED)
    device = get_device()

    logger = get_logger("train_weighted_kappa", LOGS_DIR / f"{args.run_name}.log")
    logger.info("Training Weighted-Kappa model on %s", device)

    train_loader = build_dataloader(
        args.train_csv,
        transform=get_train_transforms(args.image_size),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = build_dataloader(
        args.val_csv,
        transform=get_eval_transforms(args.image_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = CEModel(args.backbone_name, args.num_classes, pretrained=args.pretrained).to(device)
    criterion = partial(
        weighted_kappa_loss,
        num_classes=args.num_classes,
        mode=args.qwk_mode,
        epsilon=args.qwk_epsilon,
        use_log_loss=args.use_log_loss,
    )
    optimizer = get_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    best_qwk = float("-inf")
    epochs_without_improvement = 0
    history = []
    checkpoint_path = CHECKPOINTS_DIR / f"{args.run_name}_best.pt"
    history_path = METRICS_DIR / f"{args.run_name}_history.csv"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            model_type="weighted_kappa",
            num_classes=args.num_classes,
        )
        val_loss, val_metrics = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            model_type="weighted_kappa",
            num_classes=args.num_classes,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        logger.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_qwk=%.4f | val_mae=%.4f",
            epoch,
            args.epochs,
            train_loss,
            val_loss,
            val_metrics["qwk"],
            val_metrics["mae"],
        )

        if val_metrics["qwk"] > best_qwk:
            best_qwk = val_metrics["qwk"]
            epochs_without_improvement = 0
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=best_qwk,
                path=checkpoint_path,
                extra={
                    "model_type": "weighted_kappa",
                    "backbone_name": args.backbone_name,
                    "num_classes": args.num_classes,
                    "qwk_mode": args.qwk_mode,
                    "use_log_loss": args.use_log_loss,
                },
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            logger.info("Early stopping triggered after %d epochs.", epoch)
            break

    save_training_history(history, history_path)
    logger.info("Best validation QWK: %.4f", best_qwk)


if __name__ == "__main__":
    main()
