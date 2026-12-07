import numpy as np
import pandas as pd
import pytest
import torch
import torchvision.transforms.functional as TF
from sklearn.metrics import roc_auc_score

from data.augmentations import get_train_transforms, get_val_transforms
from data.dataset import DataError, ISICDataset, find_missing_images, validate_labels
from utils.metrics import compute_metrics
from utils.tta import tta_predict, tta_views

# Dataset and transforms on synthetic images written to a temp dir

def test_dataset_returns_normalised_tensor_and_label(synthetic_data):
    ds = ISICDataset(synthetic_data["df"], synthetic_data["image_dir"], transform=get_val_transforms(64))
    assert len(ds) == 8
    image, label = ds[0]
    assert image.shape == (3, 64, 64) and image.dtype == torch.float32
    assert label.dtype == torch.float32 and label.item() in (0.0, 1.0)
    assert image.mean().abs() < 5  # normalised, not raw 0..255 pixels


def test_dataset_without_labels_returns_only_image(synthetic_data):
    ds = ISICDataset(synthetic_data["df"], synthetic_data["image_dir"],
                     transform=get_val_transforms(32), has_labels=False)
    assert ds[3].shape == (3, 32, 32)


def test_train_transforms_are_random_but_seeded():
    image = np.random.default_rng(0).integers(0, 255, (40, 48, 3), dtype=np.uint8)
    a, b = get_train_transforms(64, seed=1), get_train_transforms(64, seed=1)
    first = [a(image=image)["image"] for _ in range(6)]
    assert all(torch.equal(x, b(image=image)["image"]) for x in first)
    assert any(not torch.equal(first[0], x) for x in first[1:])
    assert first[0].shape == (3, 64, 64)


def test_validate_labels_and_missing_images(synthetic_data):
    df = synthetic_data["df"]
    validate_labels(df, min_per_class=4)
    with pytest.raises(DataError, match="at least 5"):
        validate_labels(df, min_per_class=5)
    with pytest.raises(DataError, match="missing column"):
        validate_labels(df.drop(columns="target"))
    with pytest.raises(DataError, match="0 or 1"):
        validate_labels(df.assign(target=[0, 1, 2, 0, 1, 1, 0, 1]))
    with pytest.raises(DataError, match="duplicate"):
        validate_labels(pd.concat([df, df.head(1)]))

    assert find_missing_images(df, synthetic_data["image_dir"]) == []
    (synthetic_data["image_dir"] / "synthetic_0_2.jpg").unlink()
    assert find_missing_images(df, synthetic_data["image_dir"]) == ["synthetic_0_2"]


# Metrics on inputs with known answers

def test_metrics_known_values():
    labels = np.array([0, 0, 1, 1, 1])
    probs = np.array([0.1, 0.6, 0.4, 0.7, 0.9])
    m = compute_metrics(labels, probs)
    # predictions at 0.5: [0, 1, 0, 1, 1]
    assert (m["tp"], m["tn"], m["fp"], m["fn"]) == (2, 1, 1, 1)
    assert m["sensitivity"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["specificity"] == pytest.approx(0.5)
    # 5 of the 6 positive/negative pairs are ranked correctly
    assert m["auc"] == pytest.approx(5 / 6, abs=1e-4)
    assert m["auc"] == pytest.approx(roc_auc_score(labels, probs), abs=1e-4)


def test_metrics_threshold_and_edge_cases():
    labels = np.array([0, 1, 1])
    m = compute_metrics(labels, np.array([0.2, 0.3, 0.8]), threshold=0.25)
    assert (m["tp"], m["fp"]) == (2, 0)
    assert compute_metrics(labels, np.array([0.9, 0.1, 0.2]))["auc"] == 0.0
    with pytest.raises(ValueError, match="both target classes"):
        compute_metrics(np.array([1, 1]), np.array([0.2, 0.9]))


# Eight-view TTA

def test_tta_views_shape_and_distinct_symmetries():
    image = torch.randn(3, 16, 16)
    views = tta_views(image)
    assert views.shape == (8, 3, 16, 16)
    flat = views.reshape(8, -1)
    assert all(not torch.equal(flat[i], flat[j]) for i in range(8) for j in range(i + 1, 8))


def test_tta_views_match_torchvision_rotations():
    x = torch.randn(3, 9, 9)
    expected = torch.stack([x, TF.hflip(x), TF.vflip(x), TF.rotate(x, 90), TF.rotate(x, 180),
                            TF.rotate(x, 270), TF.hflip(TF.rotate(x, 90)), TF.vflip(TF.rotate(x, 90))])
    assert torch.equal(tta_views(x), expected)


def test_tta_predict_averages_eight_probabilities():
    seen = {}

    class Recorder(torch.nn.Module):
        def forward(self, x):
            seen["shape"] = tuple(x.shape)
            return torch.arange(8, dtype=torch.float32).reshape(8, 1) - 4

    prob = tta_predict(Recorder(), torch.zeros(3, 8, 8), "cpu")
    assert seen["shape"] == (8, 3, 8, 8)
    assert prob == pytest.approx(torch.sigmoid(torch.arange(8.0) - 4).mean().item())
    with pytest.raises(ValueError):
        tta_views(torch.zeros(1, 3, 8, 8))
