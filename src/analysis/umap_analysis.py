import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap

from config import DEFAULT_FIGURE_DPI, SEED
from paths import EMBEDDINGS_DIR, FIGURES_DIR, ensure_project_dirs
from src.utils.io import save_csv


def run_umap(embeddings, random_state=SEED):
    reducer = umap.UMAP(n_components=2, random_state=random_state)
    return reducer.fit_transform(embeddings)


def plot_umap(embeddings_2d, labels, save_path, title="UMAP"):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 6), dpi=DEFAULT_FIGURE_DPI)
    scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=labels, cmap="viridis", s=12, alpha=0.8)
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.title(title)
    plt.colorbar(scatter, label="Label")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run UMAP on saved embeddings.")
    parser.add_argument("--embeddings-path", required=True)
    parser.add_argument("--labels-path", required=True)
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument("--title", default="UMAP Projection")
    return parser.parse_args(argv)


def main(argv=None):
    ensure_project_dirs()
    args = parse_args(argv)

    embeddings = np.load(args.embeddings_path)
    labels = np.load(args.labels_path)
    coords = run_umap(embeddings)

    embeddings_path = Path(args.embeddings_path)
    prefix = args.output_prefix or embeddings_path.stem.replace("_embeddings", "")

    save_csv(
        pd.DataFrame({"umap_x": coords[:, 0], "umap_y": coords[:, 1], "label": labels}),
        EMBEDDINGS_DIR / f"{prefix}_umap.csv",
    )
    plot_umap(coords, labels, FIGURES_DIR / f"{prefix}_umap.png", title=args.title)

    print(f"Saved UMAP outputs for {prefix}")


if __name__ == "__main__":
    main()
