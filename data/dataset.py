from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXT = ".jpg"
REQUIRED_COLUMNS = ("image_name", "target")


class DataError(ValueError):
    """Raised when the label CSV or image folder cannot be used for training."""


def image_path(image_dir: str | Path, image_name: str) -> Path:
    return Path(image_dir) / f"{image_name}{IMAGE_EXT}"


def validate_labels(df: pd.DataFrame, min_per_class: int = 1) -> None:
    """Check the label table before any training starts."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"label CSV is missing column(s): {', '.join(missing)}")
    if df.empty:
        raise DataError("label CSV has no rows")
    if df["image_name"].isna().any():
        raise DataError("image_name has empty values")
    duplicates = df["image_name"][df["image_name"].duplicated()].unique()
    if len(duplicates):
        raise DataError(f"image_name has {len(duplicates)} duplicate(s), e.g. {duplicates[0]}")
    bad = df.loc[~df["target"].isin([0, 1]), "target"]
    if len(bad):
        raise DataError(f"target must be 0 or 1, found {bad.iloc[0]!r} in {len(bad)} row(s)")
    counts = df["target"].astype(int).value_counts()
    for label in (0, 1):
        n = int(counts.get(label, 0))
        if n < min_per_class:
            raise DataError(f"class {label} has {n} sample(s), need at least {min_per_class}")


def find_missing_images(df: pd.DataFrame, image_dir: str | Path) -> list[str]:
    return [name for name in df["image_name"].astype(str) if not image_path(image_dir, name).is_file()]


class ISICDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_dir: str, transform=None, has_labels: bool = True):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform
        self.has_labels = has_labels

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(image_path(self.image_dir, row["image_name"])).convert("RGB")

        if self.transform:
            image = self.transform(image=np.array(image))["image"]

        if self.has_labels:
            label = torch.tensor(row["target"], dtype=torch.float32)
            return image, label
        return image
