import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Small timm model built with pretrained=False, so tests never download weights.
TEST_MODEL = "resnet18"
TEST_IMAGE_SIZE = 64


def write_images(directory: Path, n_per_class: int = 4, size=(48, 40), seed: int = 0) -> pd.DataFrame:
    """Write synthetic RGB JPEGs and return the matching label table."""
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for target in (0, 1):
        for i in range(n_per_class):
            base = np.array([200, 160, 140]) if target == 0 else np.array([90, 50, 40])
            pixels = np.clip(base + rng.normal(0, 25, (size[1], size[0], 3)), 0, 255).astype(np.uint8)
            name = f"synthetic_{target}_{i}"
            Image.fromarray(pixels).save(directory / f"{name}.jpg")
            rows.append({"image_name": name, "target": target})
    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_data(tmp_path):
    image_dir = tmp_path / "images"
    df = write_images(image_dir)
    csv = tmp_path / "train.csv"
    df.to_csv(csv, index=False)
    return {"csv": csv, "image_dir": image_dir, "df": df, "root": tmp_path}
