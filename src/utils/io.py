import json
from pathlib import Path

import pandas as pd


def ensure_dir(path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_json(obj, path) -> None:
    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2)


def load_json(path):
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_csv(df: pd.DataFrame, path, index: bool = False) -> None:
    output_path = Path(path)
    ensure_dir(output_path.parent)
    df.to_csv(output_path, index=index)


def load_csv(path) -> pd.DataFrame:
    return pd.read_csv(Path(path))
