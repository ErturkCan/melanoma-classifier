import os

# Albumentations checks PyPI for a newer version on import. Training and CI
# should not depend on the network, so the check is disabled by default.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A  # noqa: E402
import cv2  # noqa: E402
from albumentations.pytorch import ToTensorV2  # noqa: E402

IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def get_train_transforms(image_size: int = IMAGE_SIZE, seed: int | None = None):
    # Albumentations keeps its own random state, so global seeds do not reach
    # it. Passing a seed makes the augmentation sequence repeatable.
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        # Same ranges as the earlier ShiftScaleRotate(0.1, 0.15, 45), which is deprecated.
        A.Affine(translate_percent=(-0.1, 0.1), scale=(0.85, 1.15), rotate=(-45, 45),
                 border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1, p=0.5),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ], seed=seed)


def get_val_transforms(image_size: int = IMAGE_SIZE):
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])
