import argparse
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile

from config import BACKBONE_NAME, DEFAULT_FIGURE_DPI, IMAGE_SIZE, NUM_CLASSES
from paths import REPORT_FIGURES_DIR, ensure_project_dirs
from src.data.transforms import get_eval_transforms
from src.models.ce_model import CEModel
from src.models.coral_model import CORALModel
from src.models.coral_utils import coral_logits_to_labels
from src.models.mse_model import MSEModel


ImageFile.LOAD_TRUNCATED_IMAGES = True

SUPPORTED_MODEL_TYPES = {"ce", "cdw_ce", "weighted_kappa", "mse", "coral"}
SUPPORTED_VISUALIZATION_MODES = {"gradcam", "predictions"}


def build_model(model_type, checkpoint, backbone_name, num_classes):
    checkpoint_backbone = checkpoint.get("backbone_name", backbone_name)
    checkpoint_num_classes = checkpoint.get("num_classes", num_classes)

    if model_type in {"ce", "cdw_ce", "weighted_kappa"}:
        model = CEModel(checkpoint_backbone, checkpoint_num_classes, pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        return model, checkpoint_num_classes
    if model_type == "mse":
        model = MSEModel(checkpoint_backbone, pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        return model, checkpoint_num_classes
    if model_type == "coral":
        model = CORALModel(checkpoint_backbone, checkpoint_num_classes, pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        return model, checkpoint_num_classes

    raise ValueError(f"Unsupported model type for Grad-CAM comparison: {model_type}")


def get_target_layer(model):
    if hasattr(model, "feature_extractor") and hasattr(model.feature_extractor, "layer4"):
        return model.feature_extractor.layer4[-1]
    raise ValueError("Could not infer a Grad-CAM target layer for this model.")


def load_examples(examples_csv, num_examples):
    df = pd.read_csv(examples_csv)
    return df.head(num_examples).reset_index(drop=True)


def prepare_image(image_path, image_size):
    with Image.open(image_path) as image:
        pil_image = image.convert("RGB")

    resized_image = pil_image.resize((image_size, image_size))
    tensor = get_eval_transforms(image_size)(pil_image).unsqueeze(0)
    return resized_image, tensor


def compute_gradcam(model, model_type, input_tensor, target_layer, device, num_classes):
    activations = []
    gradients = []

    def forward_hook(_, __, output):
        activations.append(output.detach())

    def backward_hook(_, grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    handle_forward = target_layer.register_forward_hook(forward_hook)
    handle_backward = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad(set_to_none=True)
        outputs = model(input_tensor.to(device))

        if model_type in {"ce", "cdw_ce", "weighted_kappa"}:
            probs = torch.softmax(outputs, dim=1)
            pred_class = int(torch.argmax(probs, dim=1).item())
            pred_conf = float(probs[0, pred_class].item())
            target_score = outputs[0, pred_class]
        elif model_type == "mse":
            pred_value = outputs.view(-1)[0]
            pred_class = int(torch.clamp(torch.round(pred_value), min=0, max=num_classes - 1).item())
            pred_conf = float(pred_value.item())
            target_score = pred_value
        elif model_type == "coral":
            pred_class = int(coral_logits_to_labels(outputs)[0].item())
            probs = torch.sigmoid(outputs)
            pred_conf = float(probs[0].mean().item())
            target_index = max(pred_class - 1, 0)
            target_score = outputs[0, target_index]
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        target_score.backward()

        grads = gradients[-1]
        acts = activations[-1]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam_map = (weights * acts).sum(dim=1, keepdim=True)
        cam_map = F.relu(cam_map)
        cam_map = F.interpolate(cam_map, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam_map = cam_map.squeeze().detach().cpu().numpy()

        if cam_map.max() > 0:
            cam_map = cam_map / cam_map.max()

        return pred_class, pred_conf, cam_map
    finally:
        handle_forward.remove()
        handle_backward.remove()


def compute_prediction(model, model_type, input_tensor, device, num_classes):
    with torch.no_grad():
        outputs = model(input_tensor.to(device))

        if model_type in {"ce", "cdw_ce", "weighted_kappa"}:
            probs = torch.softmax(outputs, dim=1)
            pred_class = int(torch.argmax(probs, dim=1).item())
            pred_conf = float(probs[0, pred_class].item())
            return pred_class, pred_conf
        if model_type == "mse":
            pred_value = outputs.view(-1)[0]
            pred_class = int(torch.clamp(torch.round(pred_value), min=0, max=num_classes - 1).item())
            pred_conf = float(pred_value.item())
            return pred_class, pred_conf
        if model_type == "coral":
            pred_class = int(coral_logits_to_labels(outputs)[0].item())
            probs = torch.sigmoid(outputs)
            pred_conf = float(probs[0].mean().item())
            return pred_class, pred_conf

    raise ValueError(f"Unsupported model_type: {model_type}")


def overlay_heatmap(pil_image, cam_map, alpha=0.45):
    image_np = np.asarray(pil_image).astype(np.float32) / 255.0
    heatmap = cm.jet(cam_map)[..., :3]
    overlay = np.clip((1 - alpha) * image_np + alpha * heatmap, 0.0, 1.0)
    return overlay


def create_comparison_figure(
    examples_df,
    model_a,
    model_b,
    model_type_a,
    model_type_b,
    name_a,
    name_b,
    image_size,
    num_classes,
    device,
    save_path,
):
    target_layer_a = get_target_layer(model_a)
    target_layer_b = get_target_layer(model_b)

    num_examples = len(examples_df)
    if num_examples == 0:
        return

    fig, axes = plt.subplots(num_examples, 3, figsize=(12, 4 * num_examples), dpi=DEFAULT_FIGURE_DPI)
    if num_examples == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (_, row) in enumerate(examples_df.iterrows()):
        image_path = row["path"]
        true_label = int(row["y_true"])

        pil_image, input_tensor = prepare_image(image_path, image_size=image_size)
        pred_a, conf_a, cam_a = compute_gradcam(
            model_a,
            model_type_a,
            input_tensor.clone(),
            target_layer_a,
            device,
            num_classes=num_classes,
        )
        pred_b, conf_b, cam_b = compute_gradcam(
            model_b,
            model_type_b,
            input_tensor.clone(),
            target_layer_b,
            device,
            num_classes=num_classes,
        )

        overlay_a = overlay_heatmap(pil_image, cam_a)
        overlay_b = overlay_heatmap(pil_image, cam_b)

        axes[row_idx, 0].imshow(pil_image)
        axes[row_idx, 0].axis("off")
        axes[row_idx, 0].set_title(f"Image\ntrue={true_label}", fontsize=10)

        axes[row_idx, 1].imshow(overlay_a)
        axes[row_idx, 1].axis("off")
        axes[row_idx, 1].set_title(f"{name_a}\npred={pred_a}, score={conf_a:.2f}", fontsize=10)

        axes[row_idx, 2].imshow(overlay_b)
        axes[row_idx, 2].axis("off")
        axes[row_idx, 2].set_title(f"{name_b}\npred={pred_b}, score={conf_b:.2f}", fontsize=10)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def create_prediction_only_figure(
    examples_df,
    model_a,
    model_b,
    model_type_a,
    model_type_b,
    name_a,
    name_b,
    image_size,
    num_classes,
    device,
    save_path,
):
    num_examples = len(examples_df)
    if num_examples == 0:
        return

    fig, axes = plt.subplots(num_examples, 3, figsize=(12, 4 * num_examples), dpi=DEFAULT_FIGURE_DPI)
    if num_examples == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (_, row) in enumerate(examples_df.iterrows()):
        image_path = row["path"]
        true_label = int(row["y_true"])

        pil_image, input_tensor = prepare_image(image_path, image_size=image_size)
        pred_a, conf_a = compute_prediction(
            model_a,
            model_type_a,
            input_tensor.clone(),
            device,
            num_classes=num_classes,
        )
        pred_b, conf_b = compute_prediction(
            model_b,
            model_type_b,
            input_tensor.clone(),
            device,
            num_classes=num_classes,
        )

        axes[row_idx, 0].imshow(pil_image)
        axes[row_idx, 0].axis("off")
        axes[row_idx, 0].set_title(f"Image\ntrue={true_label}", fontsize=10)

        axes[row_idx, 1].imshow(pil_image)
        axes[row_idx, 1].axis("off")
        axes[row_idx, 1].set_title(f"{name_a}\npred={pred_a}, score={conf_a:.2f}", fontsize=10)

        axes[row_idx, 2].imshow(pil_image)
        axes[row_idx, 2].axis("off")
        axes[row_idx, 2].set_title(f"{name_b}\npred={pred_b}, score={conf_b:.2f}", fontsize=10)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Create side-by-side Grad-CAM comparisons for two models.")
    parser.add_argument("--examples-csv", type=Path, required=True)
    parser.add_argument("--checkpoint-a", type=Path, required=True)
    parser.add_argument("--checkpoint-b", type=Path, required=True)
    parser.add_argument("--model-type-a", required=True, choices=sorted(SUPPORTED_MODEL_TYPES))
    parser.add_argument("--model-type-b", required=True, choices=sorted(SUPPORTED_MODEL_TYPES))
    parser.add_argument("--name-a", default="model_a")
    parser.add_argument("--name-b", default="model_b")
    parser.add_argument("--output-path", type=Path, default=REPORT_FIGURES_DIR / "gradcam_comparison.png")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    parser.add_argument("--num-examples", type=int, default=8)
    parser.add_argument("--backbone-name", default=BACKBONE_NAME)
    parser.add_argument("--visualization-mode", default="gradcam", choices=sorted(SUPPORTED_VISUALIZATION_MODES))
    return parser.parse_args(argv)


def main(argv=None):
    ensure_project_dirs()
    args = parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    examples_df = load_examples(args.examples_csv, num_examples=args.num_examples)

    checkpoint_a = torch.load(args.checkpoint_a, map_location=device)
    checkpoint_b = torch.load(args.checkpoint_b, map_location=device)

    model_a, _ = build_model(args.model_type_a, checkpoint_a, args.backbone_name, args.num_classes)
    model_b, _ = build_model(args.model_type_b, checkpoint_b, args.backbone_name, args.num_classes)
    model_a = model_a.to(device).eval()
    model_b = model_b.to(device).eval()

    if args.visualization_mode == "gradcam":
        create_comparison_figure(
            examples_df=examples_df,
            model_a=model_a,
            model_b=model_b,
            model_type_a=args.model_type_a,
            model_type_b=args.model_type_b,
            name_a=args.name_a,
            name_b=args.name_b,
            image_size=args.image_size,
            num_classes=args.num_classes,
            device=device,
            save_path=args.output_path,
        )
    else:
        create_prediction_only_figure(
            examples_df=examples_df,
            model_a=model_a,
            model_b=model_b,
            model_type_a=args.model_type_a,
            model_type_b=args.model_type_b,
            name_a=args.name_a,
            name_b=args.name_b,
            image_size=args.image_size,
            num_classes=args.num_classes,
            device=device,
            save_path=args.output_path,
        )

    print(f"Saved comparison figure to {args.output_path}")


if __name__ == "__main__":
    main()
