import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paths import AVA_CLEAN_CSV, RAW_IMAGES_DIR, RAW_METADATA_DIR, ensure_project_dirs
from src.utils.io import save_csv


def find_candidate_metadata_file(metadata_dir: Path) -> Path:
    candidates = sorted(metadata_dir.glob("*.csv")) + sorted(metadata_dir.glob("*.txt"))
    if not candidates:
        raise FileNotFoundError(
            f"No metadata file found in {metadata_dir}. Add the AVA metadata file there or pass --metadata-path."
        )
    return candidates[0]


def load_raw_metadata(metadata_path: Path) -> pd.DataFrame:
    if metadata_path.suffix.lower() == ".csv":
        return pd.read_csv(metadata_path)
    if metadata_path.suffix.lower() == ".txt":
        return pd.read_csv(metadata_path, sep=r"\s+", header=None)
    raise ValueError(f"Unsupported metadata file type: {metadata_path.suffix}")


def _normalize_columns(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    if all(isinstance(col, str) for col in df.columns):
        df.columns = [col.strip().lower() for col in df.columns]
        if "image_num" in df.columns and "image_id" not in df.columns:
            df = df.rename(columns={"image_num": "image_id"})
        return df

    num_columns = df.shape[1]
    if num_columns == 11:
        df.columns = ["image_id"] + [f"vote_{score}" for score in range(1, 11)]
        return df
    if num_columns == 12:
        df = df.iloc[:, 1:].copy()
        df.columns = ["image_id"] + [f"vote_{score}" for score in range(1, 11)]
        return df

    raise ValueError(
        "Could not infer AVA metadata schema automatically. "
        "Expected either named columns or 11/12 unnamed columns with image_id and score counts."
    )


def compute_mean_score_from_distribution(df: pd.DataFrame) -> pd.Series:
    vote_columns = [f"vote_{score}" for score in range(1, 11)]
    vote_values = df[vote_columns].to_numpy(dtype=float)
    score_values = np.arange(1, 11, dtype=float)
    totals = vote_values.sum(axis=1)
    weighted = (vote_values * score_values).sum(axis=1)
    mean_scores = np.divide(weighted, totals, out=np.zeros_like(weighted), where=totals > 0)
    return pd.Series(mean_scores, index=df.index)


def build_dataframe(raw_df: pd.DataFrame, images_dir: Path) -> pd.DataFrame:
    df = _normalize_columns(raw_df)

    vote_columns = [column for column in df.columns if column.startswith("vote_")]
    if "mean_score" not in df.columns:
        if len(vote_columns) != 10:
            raise ValueError("Need either a mean_score column or vote_1 to vote_10 columns to compute it.")
        df["mean_score"] = compute_mean_score_from_distribution(df)

    if "num_votes" not in df.columns:
        if vote_columns:
            vote_totals = df[vote_columns].sum(axis=1)
            if np.allclose(vote_totals.to_numpy(dtype=float), 1.0, atol=1e-4):
                df["num_votes"] = np.nan
                df["distribution_total"] = vote_totals.astype(float)
            else:
                df["num_votes"] = vote_totals
        else:
            df["num_votes"] = np.nan

    if "image_path" not in df.columns:
        df["image_path"] = df["image_id"].astype(str).map(lambda image_id: str(images_dir / f"{image_id}.jpg"))

    keep_columns = ["image_id", "image_path", "mean_score", "num_votes"]
    optional_columns = [column for column in ["semantic_tag", "style_tag", "distribution_total"] if column in df.columns]
    output_df = df[keep_columns + optional_columns].copy()
    output_df["image_id"] = output_df["image_id"].astype(str)
    output_df["mean_score"] = output_df["mean_score"].astype(float)
    return output_df


def validate_image_paths(df: pd.DataFrame) -> pd.DataFrame:
    exists_mask = df["image_path"].map(lambda path: Path(path).exists())
    return df.loc[exists_mask].reset_index(drop=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Prepare a clean AVA metadata CSV.")
    parser.add_argument("--metadata-path", type=Path, default=None)
    parser.add_argument("--images-dir", type=Path, default=RAW_IMAGES_DIR)
    parser.add_argument("--output-path", type=Path, default=AVA_CLEAN_CSV)
    parser.add_argument("--keep-missing-images", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    ensure_project_dirs()
    args = parse_args(argv)

    metadata_path = args.metadata_path or find_candidate_metadata_file(RAW_METADATA_DIR)
    raw_df = load_raw_metadata(metadata_path)
    clean_df = build_dataframe(raw_df, args.images_dir)

    if not args.keep_missing_images:
        clean_df = validate_image_paths(clean_df)

    clean_df = clean_df.dropna(subset=["image_id", "image_path", "mean_score"]).drop_duplicates(subset=["image_id"])
    save_csv(clean_df, args.output_path)

    print(f"Saved clean AVA metadata to {args.output_path}")
    print(f"Rows: {len(clean_df)}")


if __name__ == "__main__":
    main()
