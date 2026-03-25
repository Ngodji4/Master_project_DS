import argparse

import numpy as np
from sklearn.metrics import silhouette_score

from paths import METRICS_DIR, ensure_project_dirs
from src.utils.io import save_json


def compute_silhouette(embeddings, labels):
    return float(silhouette_score(embeddings, labels))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compute silhouette score on saved embeddings.")
    parser.add_argument("--embeddings-path", required=True)
    parser.add_argument("--labels-path", required=True)
    parser.add_argument("--output-path", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    ensure_project_dirs()
    args = parse_args(argv)

    embeddings = np.load(args.embeddings_path)
    labels = np.load(args.labels_path)
    score = compute_silhouette(embeddings, labels)

    output_path = args.output_path or (METRICS_DIR / "silhouette_score.json")
    save_json({"silhouette_score": score}, output_path)

    print(f"Silhouette score: {score:.4f}")


if __name__ == "__main__":
    main()
