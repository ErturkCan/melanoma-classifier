import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from data.augmentations import get_train_transforms, get_val_transforms
from predict import predict
from train import train_fold
from utils.config import load_config
from utils.metrics import compute_metrics
from utils.tta import tta_predict


class TinyClassifier(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 1))
    def forward(self, x):
        return self.net(x)


def local_loader(dataset, **kwargs):
    kwargs["num_workers"] = 0
    kwargs["pin_memory"] = False
    return DataLoader(dataset, **kwargs)


class PipelineTests(unittest.TestCase):
    def test_metrics_and_single_class_error(self):
        scores = compute_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
        self.assertEqual(scores["auc"], 1.0)
        with self.assertRaisesRegex(ValueError, "both target classes"):
            compute_metrics(np.array([0]), np.array([0.1]))

    def test_image_transforms_and_tta(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        for transform in (get_train_transforms(), get_val_transforms()):
            self.assertEqual(tuple(transform(image=image)["image"].shape), (3, 224, 224))
        score = tta_predict(TinyClassifier(), torch.zeros(3, 224, 224), "cpu")
        self.assertTrue(0 <= score <= 1)

    def test_train_with_single_item_validation_batches_and_predict(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as d:
            try:
                os.chdir(d)
                Path("models").mkdir()
                for i in range(4):
                    Image.new("RGB", (16, 16), (i * 60,) * 3).save(f"{i}.jpg")
                frame = pd.DataFrame({"image_name": [str(i) for i in range(4)], "target": [0, 1, 0, 1]})
                def loader(dataset, **kwargs):
                    if not kwargs.get("sampler"):
                        kwargs["batch_size"] = 1
                    return local_loader(dataset, **kwargs)
                config = load_config(overrides={
                    "train.batch_size": 2, "model.name": "tiny", "model.pretrained": False,
                    "train.lr": 0.001, "train.epochs": 1, "device": "cpu",
                })
                with patch("train.MelanomaClassifier", TinyClassifier), patch("train.DataLoader", loader):
                    result = train_fold(1, frame, frame, d, config)
                    self.assertTrue(0 <= result["best_auc"] <= 1)
                # Save a known local checkpoint even when AUC is zero.
                torch.save(TinyClassifier().state_dict(), "models/tiny.pth")
                with patch("models.classifier.MelanomaClassifier", TinyClassifier):
                    result = predict("0.jpg", "models/tiny.pth", model_name="tiny")
                    self.assertTrue(0 <= result["probability"] <= 1)
            finally:
                os.chdir(previous)
