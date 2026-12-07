"""Seeding and determinism settings shared by training and tests."""

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and torch, and optionally force deterministic kernels.

    Albumentations keeps its own random state, so the train transforms are
    seeded separately (see ``data.augmentations.get_train_transforms``) and
    DataLoader workers reseed them in ``seed_worker``.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS generators
    # Only affects child processes, such as spawned DataLoader workers.
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        # Required by cuBLAS for deterministic matmuls on CUDA >= 10.2.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # warn_only: some ops (mostly on MPS and a few CUDA kernels) have no
        # deterministic implementation; warn instead of stopping the run.
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: give each worker its own derived seed.

    torch sets ``initial_seed()`` per worker from the DataLoader generator, so
    the result is repeatable when that generator is seeded.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    info = torch.utils.data.get_worker_info()
    transform = getattr(info.dataset, "transform", None) if info else None
    if hasattr(transform, "set_random_seed"):
        transform.set_random_seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)
