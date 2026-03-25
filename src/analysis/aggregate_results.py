import argparse
import json
from pathlib import Path

from paths import METRICS_DIR, REPORT_TABLES_DIR, ensure_project_dirs


MODEL_ORDER = {
    "ce": 0,
    "mse": 1,
    "coral": 2,
    "cdw_ce": 3,
    "weighted_kappa": 4,
}


def parse_dataset_and_model(stem: str):
    name = stem.replace("_test_metrics", "")
    if name.startswith("dr_"):
        return "DR", name[len("dr_") :]
    if name.startswith("ava10k_"):
        return "AVA-10k", name[len("ava10k_") :]
    return "Other", name


def load_rows(metrics_dir: Path):
    rows = []
    for file_path in sorted(metrics_dir.glob("*_test_metrics.json")):
        with file_path.open("r", encoding="utf-8") as handle:
            metrics = json.load(handle)

        dataset, model = parse_dataset_and_model(file_path.stem)
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "mae": metrics["mae"],
                "qwk": metrics["qwk"],
                "distance_0": metrics["distance_0"],
                "distance_1": metrics["distance_1"],
                "distance_2": metrics["distance_2"],
                "distance_3plus": metrics["distance_3plus"],
            }
        )

    rows.sort(key=lambda row: (row["dataset"], MODEL_ORDER.get(row["model"], 999), row["model"]))
    return rows


def write_csv(rows, output_path: Path):
    headers = [
        "dataset",
        "model",
        "accuracy",
        "macro_f1",
        "mae",
        "qwk",
        "distance_0",
        "distance_1",
        "distance_2",
        "distance_3plus",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(headers) + "\n")
        for row in rows:
            values = [str(row[header]) for header in headers]
            handle.write(",".join(values) + "\n")


def write_markdown(rows, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "Dataset",
        "Model",
        "Accuracy",
        "Macro-F1",
        "MAE",
        "QWK",
        "Dist-0",
        "Dist-1",
        "Dist-2",
        "Dist-3+",
    ]
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write("| " + " | ".join(headers) + " |\n")
        handle.write("|" + "|".join(["---"] * len(headers)) + "|\n")
        for row in rows:
            handle.write(
                "| "
                + " | ".join(
                    [
                        row["dataset"],
                        row["model"],
                        f"{row['accuracy']:.4f}",
                        f"{row['macro_f1']:.4f}",
                        f"{row['mae']:.4f}",
                        f"{row['qwk']:.4f}",
                        f"{row['distance_0']:.4f}",
                        f"{row['distance_1']:.4f}",
                        f"{row['distance_2']:.4f}",
                        f"{row['distance_3plus']:.4f}",
                    ]
                )
                + " |\n"
            )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Aggregate test metrics into final comparison tables.")
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    parser.add_argument("--output-csv", type=Path, default=REPORT_TABLES_DIR / "final_metrics_table.csv")
    parser.add_argument("--output-md", type=Path, default=REPORT_TABLES_DIR / "final_metrics_table.md")
    return parser.parse_args(argv)


def main(argv=None):
    ensure_project_dirs()
    args = parse_args(argv)
    rows = load_rows(args.metrics_dir)
    write_csv(rows, args.output_csv)
    write_markdown(rows, args.output_md)
    print(f"Saved final metrics table to {args.output_csv}")
    print(f"Saved markdown table to {args.output_md}")


if __name__ == "__main__":
    main()
