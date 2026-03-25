import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import BINNING_STRATEGY, MEAN_SCORE_MAX, MEAN_SCORE_MIN, NUM_CLASSES, SEED, TEST_RATIO, TRAIN_RATIO, VAL_RATIO
from paths import AVA_CLEAN_CSV, AVA_TEST_CSV, AVA_TRAIN_CSV, AVA_VAL_CSV, ensure_project_dirs
from src.utils.io import load_csv, save_csv


def fixed_interval_binning(mean_scores: pd.Series, num_classes: int = NUM_CLASSES) -> pd.Series:
    bins = np.linspace(MEAN_SCORE_MIN, MEAN_SCORE_MAX, num_classes + 1)
    bins[-1] += 1e-8
    labels = pd.cut(mean_scores, bins=bins, labels=False, include_lowest=True)
    return labels.astype(int)


def quantile_binning(mean_scores: pd.Series, num_classes: int = NUM_CLASSES) -> pd.Series:
    ranked_scores = mean_scores.rank(method="first")
    labels = pd.qcut(ranked_scores, q=num_classes, labels=False)
    return labels.astype(int)


def add_ordinal_labels(df: pd.DataFrame, strategy: str = BINNING_STRATEGY, num_classes: int = NUM_CLASSES) -> pd.DataFrame:
    output_df = df.copy()
    if strategy == "quantile":
        output_df["ordinal_label"] = quantile_binning(output_df["mean_score"], num_classes)
    elif strategy == "fixed":
        output_df["ordinal_label"] = fixed_interval_binning(output_df["mean_score"], num_classes)
    else:
        raise ValueError(f"Unknown binning strategy: {strategy}")
    return output_df


def stratified_subsample(df: pd.DataFrame, sample_size: int, seed: int = SEED) -> pd.DataFrame:
    if sample_size >= len(df):
        return df.reset_index(drop=True)

    sampled_df, _ = train_test_split(
        df,
        train_size=sample_size,
        stratify=df["ordinal_label"],
        random_state=seed,
    )
    return sampled_df.reset_index(drop=True)


def stratified_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
):
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Train, validation, and test ratios must sum to 1.0.")

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        stratify=df["ordinal_label"],
        random_state=seed,
    )

    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["ordinal_label"],
        random_state=seed,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def summarize_class_distribution(df: pd.DataFrame) -> pd.Series:
    return df["ordinal_label"].value_counts(normalize=True).sort_index()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Create ordinal labels and dataset splits.")
    parser.add_argument("--input-path", default=str(AVA_CLEAN_CSV))
    parser.add_argument("--strategy", default=BINNING_STRATEGY, choices=["quantile", "fixed"])
    parser.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    parser.add_argument("--sample-size", type=int, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    ensure_project_dirs()
    args = parse_args(argv)

    df = load_csv(args.input_path)
    df = add_ordinal_labels(df, strategy=args.strategy, num_classes=args.num_classes)
    if args.sample_size is not None:
        df = stratified_subsample(df, sample_size=args.sample_size)
    train_df, val_df, test_df = stratified_split(df)

    save_csv(df, AVA_CLEAN_CSV)
    save_csv(train_df, AVA_TRAIN_CSV)
    save_csv(val_df, AVA_VAL_CSV)
    save_csv(test_df, AVA_TEST_CSV)

    print("Saved labeled datasets:")
    print(f"  train: {AVA_TRAIN_CSV} ({len(train_df)} rows)")
    print(f"  val:   {AVA_VAL_CSV} ({len(val_df)} rows)")
    print(f"  test:  {AVA_TEST_CSV} ({len(test_df)} rows)")
    print("Train class distribution:")
    print(summarize_class_distribution(train_df).to_string())


if __name__ == "__main__":
    main()
