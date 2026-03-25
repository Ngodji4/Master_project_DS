from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import BATCH_SIZE, NUM_WORKERS


class DRDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(self.csv_path)
        self.transform = transform

        required_columns = {"image_path", "label"}
        missing_columns = required_columns.difference(self.df.columns)
        if missing_columns:
            raise ValueError(f"Missing required columns in {self.csv_path}: {sorted(missing_columns)}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        label = int(row["label"])
        return {
            "image": image,
            "label": torch.tensor(label, dtype=torch.long),
            "score": torch.tensor(float(label), dtype=torch.float32),
            "path": str(row["image_path"]),
        }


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
    dataset = DRDataset(csv_path=csv_path, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
