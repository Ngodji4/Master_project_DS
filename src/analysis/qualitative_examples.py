import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from config import DEFAULT_FIGURE_DPI
from paths import REPORT_FIGURES_DIR, REPORT_TABLES_DIR, ensure_project_dirs
from src.utils.io import ensure_dir, save_csv, save_json


def add_error_distance(pred_df: pd.DataFrame, pred_col: str = "y_pred") -> pd.DataFrame:
    output_df = pred_df.copy()
    output_df["distance"] = (output_df["y_true"] - output_df[pred_col]).abs()
    return output_df


def find_long_distance_errors(pred_df: pd.DataFrame, min_distance: int = 2) -> pd.DataFrame:
    output_df = add_error_distance(pred_df)
    return output_df.loc[output_df["distance"] >= min_distance].sort_values("distance", ascending=False).reset_index(drop=True)


def merge_prediction_frames(pred_df_a: pd.DataFrame, pred_df_b: pd.DataFrame, name_a: str, name_b: str) -> pd.DataFrame:
    df_a = pred_df_a.rename(columns={"y_pred": f"pred_{name_a}", "score": f"score_{name_a}"})
    df_b = pred_df_b.rename(columns={"y_pred": f"pred_{name_b}", "score": f"score_{name_b}"})

    merged = df_a.merge(df_b[["path", f"pred_{name_b}"]], on="path", how="inner")
    merged["distance_" + name_a] = (merged["y_true"] - merged[f"pred_{name_a}"]).abs()
    merged["distance_" + name_b] = (merged["y_true"] - merged[f"pred_{name_b}"]).abs()
    merged["improvement_" + name_b] = merged["distance_" + name_a] - merged["distance_" + name_b]
    return merged


def find_disagreements(pred_df_a: pd.DataFrame, pred_df_b: pd.DataFrame, name_a: str, name_b: str) -> pd.DataFrame:
    merged = merge_prediction_frames(pred_df_a, pred_df_b, name_a=name_a, name_b=name_b)
    return merged.loc[merged[f"pred_{name_a}"] != merged[f"pred_{name_b}"]].reset_index(drop=True)


def select_improved_examples(merged_df: pd.DataFrame, name_a: str, name_b: str, min_improvement: int = 1, top_k: int = 12):
    improvement_col = f"improvement_{name_b}"
    distance_a = f"distance_{name_a}"
    distance_b = f"distance_{name_b}"
    subset = merged_df.loc[merged_df[improvement_col] >= min_improvement].copy()
    subset = subset.sort_values([improvement_col, distance_a, distance_b], ascending=[False, False, True])
    return subset.head(top_k).reset_index(drop=True)


def summarize_pairwise_comparison(merged_df: pd.DataFrame, name_a: str, name_b: str):
    improvement_col = f"improvement_{name_b}"
    summary = {
        f"{name_b}_better_count": int((merged_df[improvement_col] > 0).sum()),
        f"{name_a}_better_count": int((merged_df[improvement_col] < 0).sum()),
        "same_distance_count": int((merged_df[improvement_col] == 0).sum()),
        f"mean_improvement_for_{name_b}": float(merged_df[improvement_col].mean()),
    }
    return summary


def _open_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def save_example_grid(example_rows: pd.DataFrame, save_path, title_builder, num_examples: int = 12):
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    rows = example_rows.head(num_examples)
    if rows.empty:
        return

    num_cols = 3
    num_rows = (len(rows) + num_cols - 1) // num_cols
    plt.figure(figsize=(4 * num_cols, 4.2 * num_rows), dpi=DEFAULT_FIGURE_DPI)

    for idx, (_, row) in enumerate(rows.iterrows(), start=1):
        plt.subplot(num_rows, num_cols, idx)
        image = _open_image(row["path"])
        plt.imshow(image)
        plt.axis("off")
        plt.title(title_builder(row), fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def load_predictions(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def run_single_model_analysis(pred_path: Path, model_name: str, output_prefix: str, min_distance: int, num_examples: int):
    pred_df = load_predictions(pred_path)
    long_errors = find_long_distance_errors(pred_df, min_distance=min_distance)

    save_csv(long_errors, REPORT_TABLES_DIR / f"{output_prefix}_long_errors.csv")
    save_example_grid(
        long_errors,
        REPORT_FIGURES_DIR / f"{output_prefix}_long_errors_grid.png",
        title_builder=lambda row: f"true={row['y_true']} pred={row['y_pred']}\ndist={row['distance']}",
        num_examples=num_examples,
    )

    summary = {
        "num_examples": int(len(pred_df)),
        "num_long_errors": int(len(long_errors)),
        "long_error_rate": float(len(long_errors) / max(len(pred_df), 1)),
    }
    save_json(summary, REPORT_TABLES_DIR / f"{output_prefix}_summary.json")


def run_pairwise_analysis(
    pred_a_path: Path,
    pred_b_path: Path,
    name_a: str,
    name_b: str,
    output_prefix: str,
    min_improvement: int,
    num_examples: int,
):
    pred_df_a = load_predictions(pred_a_path)
    pred_df_b = load_predictions(pred_b_path)
    merged = merge_prediction_frames(pred_df_a, pred_df_b, name_a=name_a, name_b=name_b)
    disagreements = find_disagreements(pred_df_a, pred_df_b, name_a=name_a, name_b=name_b)
    improved_for_b = select_improved_examples(
        disagreements,
        name_a=name_a,
        name_b=name_b,
        min_improvement=min_improvement,
        top_k=num_examples,
    )
    improved_for_a = select_improved_examples(
        disagreements.rename(
            columns={
                f"pred_{name_a}": f"pred_{name_b}",
                f"pred_{name_b}": f"pred_{name_a}",
                f"distance_{name_a}": f"distance_{name_b}",
                f"distance_{name_b}": f"distance_{name_a}",
                f"improvement_{name_b}": f"improvement_{name_a}",
            }
        ),
        name_a=name_b,
        name_b=name_a,
        min_improvement=min_improvement,
        top_k=num_examples,
    )

    save_csv(merged, REPORT_TABLES_DIR / f"{output_prefix}_merged.csv")
    save_csv(disagreements, REPORT_TABLES_DIR / f"{output_prefix}_disagreements.csv")
    save_csv(improved_for_b, REPORT_TABLES_DIR / f"{output_prefix}_{name_b}_better_examples.csv")
    save_csv(improved_for_a, REPORT_TABLES_DIR / f"{output_prefix}_{name_a}_better_examples.csv")

    save_json(
        summarize_pairwise_comparison(merged, name_a=name_a, name_b=name_b),
        REPORT_TABLES_DIR / f"{output_prefix}_summary.json",
    )

    save_example_grid(
        improved_for_b,
        REPORT_FIGURES_DIR / f"{output_prefix}_{name_b}_better_grid.png",
        title_builder=lambda row: (
            f"true={row['y_true']}\n"
            f"{name_a}={row[f'pred_{name_a}']} (d={row[f'distance_{name_a}']})\n"
            f"{name_b}={row[f'pred_{name_b}']} (d={row[f'distance_{name_b}']})"
        ),
        num_examples=num_examples,
    )

    save_example_grid(
        improved_for_a,
        REPORT_FIGURES_DIR / f"{output_prefix}_{name_a}_better_grid.png",
        title_builder=lambda row: (
            f"true={row['y_true']}\n"
            f"{name_a}={row[f'pred_{name_a}']} (d={row[f'distance_{name_a}']})\n"
            f"{name_b}={row[f'pred_{name_b}']} (d={row[f'distance_{name_b}']})"
        ),
        num_examples=num_examples,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Generate qualitative error analyses from prediction CSV files.")
    parser.add_argument("--pred-a", type=Path, required=True)
    parser.add_argument("--pred-b", type=Path, default=None)
    parser.add_argument("--name-a", default="model_a")
    parser.add_argument("--name-b", default="model_b")
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--min-distance", type=int, default=2)
    parser.add_argument("--min-improvement", type=int, default=1)
    parser.add_argument("--num-examples", type=int, default=12)
    return parser.parse_args(argv)


def main(argv=None):
    ensure_project_dirs()
    args = parse_args(argv)

    if args.pred_b is None:
        run_single_model_analysis(
            pred_path=args.pred_a,
            model_name=args.name_a,
            output_prefix=args.output_prefix,
            min_distance=args.min_distance,
            num_examples=args.num_examples,
        )
        return

    run_pairwise_analysis(
        pred_a_path=args.pred_a,
        pred_b_path=args.pred_b,
        name_a=args.name_a,
        name_b=args.name_b,
        output_prefix=args.output_prefix,
        min_improvement=args.min_improvement,
        num_examples=args.num_examples,
    )


if __name__ == "__main__":
    main()
