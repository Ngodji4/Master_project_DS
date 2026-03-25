import argparse
from pathlib import Path

import pandas as pd

from paths import DR_FULL_CSV, DR_IMAGES_DIR, DR_METADATA_CSV, ensure_project_dirs
from src.utils.io import save_csv


LABEL_TO_FOLDER = {
    0: "No_DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferate_DR",
}


def resolve_image_path(images_root: Path, image_id: str, label: int) -> Path:
    preferred = images_root / LABEL_TO_FOLDER[label] / f"{image_id}.png"
    if preferred.exists():
        return preferred

    matches = list(images_root.glob(f"**/{image_id}.png"))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Could not find image for id '{image_id}' under {images_root}")


def build_dr_dataframe(csv_path: Path, images_root: Path, keep_missing_images: bool = False) -> pd.DataFrame:
    df = pd.read_csv(csv_path).rename(columns={"diagnosis": "label"})

    required_columns = {"id_code", "label"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns in {csv_path}: {sorted(missing_columns)}")

    rows = []
    missing_images = 0
    for row in df.itertuples(index=False):
        image_id = str(row.id_code)
        label = int(row.label)
        try:
            image_path = resolve_image_path(images_root, image_id, label)
        except FileNotFoundError:
            missing_images += 1
            if keep_missing_images:
                image_path = images_root / LABEL_TO_FOLDER[label] / f"{image_id}.png"
            else:
                continue

        rows.append(
            {
                "image_id": image_id,
                "image_path": str(image_path),
                "label": label,
                "class_name": LABEL_TO_FOLDER[label],
            }
        )

    output_df = pd.DataFrame(rows).drop_duplicates(subset=["image_id"]).reset_index(drop=True)
    if missing_images:
        print(f"Missing images skipped: {missing_images}")
    return output_df


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Prepare a clean diabetic retinopathy CSV with image paths and labels.")
    parser.add_argument("--csv-path", type=Path, default=DR_METADATA_CSV)
    parser.add_argument("--images-root", type=Path, default=DR_IMAGES_DIR)
    parser.add_argument("--output-path", type=Path, default=DR_FULL_CSV)
    parser.add_argument("--keep-missing-images", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    ensure_project_dirs()
    args = parse_args(argv)

    full_df = build_dr_dataframe(
        csv_path=args.csv_path,
        images_root=args.images_root,
        keep_missing_images=args.keep_missing_images,
    )
    save_csv(full_df, args.output_path)

    print(f"Saved DR metadata to {args.output_path}")
    print(f"Rows: {len(full_df)}")
    print(full_df["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
