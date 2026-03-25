from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from config import DEFAULT_FIGURE_DPI
from src.utils.io import ensure_dir


def compute_confusion_matrix(y_true, y_pred, num_classes):
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))


def plot_confusion_matrix(cm, class_names, save_path):
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    plt.figure(figsize=(6, 5), dpi=DEFAULT_FIGURE_DPI)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
