from pathlib import Path
import warnings

import pandas as pd
import torch
from PIL import Image, ImageFile, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset

from config import BATCH_SIZE, NUM_WORKERS

ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore", message="Truncated File Read")


LABEL_COLUMN_CANDIDATES = ("label", "ordinal_label")
SCORE_COLUMN_CANDIDATES = ("mean_score", "score")


def infer_label_column(df: pd.DataFrame) -> str:
    for column in LABEL_COLUMN_CANDIDATES:
        if column in df.columns:
            return column
    raise ValueError(f"Could not find a label column in CSV. Expected one of: {LABEL_COLUMN_CANDIDATES}")


def infer_score_column(df: pd.DataFrame):
    for column in SCORE_COLUMN_CANDIDATES:
        if column in df.columns:
            return column
    return None


class OrdinalImageDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(self.csv_path)
        self.transform = transform
        self.bad_indices = set()
        self.max_skip_retries = 25

        if "image_path" not in self.df.columns:
            raise ValueError(f"Missing required column 'image_path' in {self.csv_path}")

        self.label_column = infer_label_column(self.df)
        self.score_column = infer_score_column(self.df)

    def __len__(self):
        return len(self.df)

    def _build_sample(self, row):
        with Image.open(row["image_path"]) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = int(row[self.label_column])
        if self.score_column is not None:
            score = float(row[self.score_column])
        else:
            score = float(label)

        return {
            "image": image,
            "label": torch.tensor(label, dtype=torch.long),
            "score": torch.tensor(score, dtype=torch.float32),
            "path": str(row["image_path"]),
        }

    def __getitem__(self, idx):
        dataset_size = len(self.df)
        retries = min(self.max_skip_retries, dataset_size)

        for offset in range(retries):
            current_idx = (idx + offset) % dataset_size
            if current_idx in self.bad_indices:
                continue

            row = self.df.iloc[current_idx]
            try:
                return self._build_sample(row)
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                self.bad_indices.add(current_idx)
                warnings.warn(f"Skipping unreadable image: {row['image_path']} ({exc})")

        raise RuntimeError(
            f"Could not load a valid image after {retries} retries starting from index {idx} in {self.csv_path}"
        )


def load_split_dataframe(csv_path):
    return pd.read_csv(Path(csv_path))


def build_dataloader(
    csv_path,
    transform=None,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False,
):
    dataset = OrdinalImageDataset(csv_path=csv_path, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
