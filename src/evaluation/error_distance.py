from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from config import DEFAULT_FIGURE_DPI
from src.utils.io import ensure_dir


def compute_error_distances(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return np.abs(y_true - y_pred)


def distance_distribution(y_true, y_pred):
    distances = compute_error_distances(y_true, y_pred)
    if distances.size == 0:
        return {"distance_0": 0.0, "distance_1": 0.0, "distance_2": 0.0, "distance_3plus": 0.0}

    return {
        "distance_0": float(np.mean(distances == 0)),
        "distance_1": float(np.mean(distances == 1)),
        "distance_2": float(np.mean(distances == 2)),
        "distance_3plus": float(np.mean(distances >= 3)),
    }


def plot_error_distance_histogram(y_true, y_pred, save_path):
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    distances = compute_error_distances(y_true, y_pred)
    if distances.size == 0:
        return

    max_distance = int(distances.max())
    bins = np.arange(max_distance + 2) - 0.5

    plt.figure(figsize=(6, 4), dpi=DEFAULT_FIGURE_DPI)
    plt.hist(distances, bins=bins, edgecolor="black")
    plt.xticks(range(max_distance + 1))
    plt.xlabel("Absolute error distance")
    plt.ylabel("Count")
    plt.title("Prediction Error Distances")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
