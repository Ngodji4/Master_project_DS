import argparse

import numpy as np
from sklearn.model_selection import train_test_split

from config import SEED, TEST_RATIO, TRAIN_RATIO, VAL_RATIO
from paths import DR_FULL_CSV, DR_TEST_CSV, DR_TRAIN_CSV, DR_VAL_CSV, ensure_project_dirs
from src.utils.io import load_csv, save_csv


def stratified_split(df, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, test_ratio=TEST_RATIO, seed=SEED):
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Train, validation, and test ratios must sum to 1.0.")

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        stratify=df["label"],
        random_state=seed,
    )

    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label"],
        random_state=seed,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Create train/val/test splits for the DR dataset.")
    parser.add_argument("--input-path", default=str(DR_FULL_CSV))
    return parser.parse_args(argv)


def main(argv=None):
    ensure_project_dirs()
    args = parse_args(argv)

    df = load_csv(args.input_path)
    train_df, val_df, test_df = stratified_split(df)

    save_csv(train_df, DR_TRAIN_CSV)
    save_csv(val_df, DR_VAL_CSV)
    save_csv(test_df, DR_TEST_CSV)

    print(f"Saved train split: {DR_TRAIN_CSV} ({len(train_df)} rows)")
    print(f"Saved val split:   {DR_VAL_CSV} ({len(val_df)} rows)")
    print(f"Saved test split:  {DR_TEST_CSV} ({len(test_df)} rows)")


if __name__ == "__main__":
    main()
