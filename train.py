import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, WeightedRandomSampler

from data.augmentations import get_train_transforms, get_val_transforms
from data.dataset import DataError, ISICDataset, find_missing_images, validate_labels
from models.classifier import MelanomaClassifier
from utils.config import ConfigError, load_config, parse_override
from utils.metrics import compute_metrics
from utils.runlog import RunLogger, environment_info, file_sha256
from utils.seed import make_generator, seed_everything, seed_worker

log = logging.getLogger("train")


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise ConfigError("device is cuda but CUDA is not available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ConfigError("device is mps but MPS is not available")
    return torch.device(name)


def get_sampler(labels, generator: torch.Generator | None = None):
    # Oversample the minority class (melanoma) to counter heavy class imbalance
    labels = np.asarray(labels, dtype=int)
    class_counts = np.bincount(labels)
    weights = 1.0 / class_counts[labels]
    return WeightedRandomSampler(weights, len(weights), generator=generator)


def fold_seed_for(seed: int, fold: int) -> int:
    # SeedSequence mixes both values, so (42, 2) and (43, 1) do not collide as seed + fold would.
    return int(np.random.SeedSequence([seed, fold]).generate_state(1)[0])


def train_fold(fold, train_df, val_df, image_dir, config, device=None) -> dict:
    """Train one fold and return its record: metrics at the best epoch and per-epoch history.

    The checkpoint with the highest validation AUC is kept. Each fold gets its
    own seed derived from (seed, fold), so a single fold can be rerun on its own.
    """
    device = device or resolve_device(config["device"])
    tc = config["train"]
    fold_seed = fold_seed_for(config["seed"], fold)
    seed_everything(fold_seed, config["deterministic"])

    image_size = config["data"]["image_size"]
    train_ds = ISICDataset(train_df, image_dir, transform=get_train_transforms(image_size, seed=fold_seed))
    val_ds = ISICDataset(val_df, image_dir, transform=get_val_transforms(image_size))

    sampler = get_sampler(train_df["target"].values, generator=make_generator(fold_seed))
    pin = device.type == "cuda"
    # BatchNorm cannot train on a batch of one, so drop a trailing single-image batch.
    drop_last = len(train_ds) % tc["batch_size"] == 1
    train_loader = DataLoader(train_ds, batch_size=tc["batch_size"], sampler=sampler,
                              num_workers=tc["num_workers"], pin_memory=pin, drop_last=drop_last,
                              worker_init_fn=seed_worker, generator=make_generator(fold_seed))
    val_loader = DataLoader(val_ds, batch_size=tc["batch_size"] * 2, shuffle=False,
                            num_workers=tc["num_workers"], pin_memory=pin)

    mc = config["model"]
    model = MelanomaClassifier(mc["name"], pretrained=mc["pretrained"], dropout=mc["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tc["epochs"])
    criterion = nn.BCEWithLogitsLoss()

    checkpoint = Path(config["output"]["checkpoint_dir"]) / f"fold{fold}_best.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = None
    history = []
    started = time.perf_counter()

    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        train_loss, n_batches = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            n_batches += 1
        train_loss /= max(n_batches, 1)

        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                probs = torch.sigmoid(model(images.to(device))).cpu().reshape(-1)
                all_probs.extend(probs.numpy())
                all_labels.extend(labels.numpy())

        metrics = compute_metrics(np.array(all_labels), np.array(all_probs),
                                  threshold=config["inference"]["threshold"])
        lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": round(train_loss, 6), "auc": metrics["auc"],
                        "sensitivity": metrics["sensitivity"], "specificity": metrics["specificity"],
                        "lr": lr})
        log.info("fold %d | epoch %d/%d | loss %.4f | AUC %.4f | sens %.4f | spec %.4f",
                 fold, epoch, tc["epochs"], train_loss, metrics["auc"],
                 metrics["sensitivity"], metrics["specificity"])

        if best is None or metrics["auc"] > best["best_auc"]:
            best = {"best_epoch": epoch, "best_auc": metrics["auc"], "train_loss": round(train_loss, 6),
                    **{k: metrics[k] for k in ("sensitivity", "specificity", "tp", "tn", "fp", "fn")}}
            torch.save(model.state_dict(), checkpoint)

        scheduler.step()

    log.info("fold %d best AUC %.4f at epoch %d", fold, best["best_auc"], best["best_epoch"])
    return {
        "fold": fold,
        **best,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "seconds": round(time.perf_counter() - started, 1),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "history": history,
    }


def load_training_data(config: dict) -> pd.DataFrame:
    csv_path = Path(config["data"]["csv"])
    if not csv_path.is_file():
        raise DataError(f"label CSV not found: {csv_path}")
    image_dir = Path(config["data"]["image_dir"])
    if not image_dir.is_dir():
        raise DataError(f"image directory not found: {image_dir}")

    df = pd.read_csv(csv_path)
    validate_labels(df, min_per_class=config["train"]["folds"])
    df["image_name"] = df["image_name"].astype(str)
    df["target"] = df["target"].astype(int)
    missing = find_missing_images(df, image_dir)
    if missing:
        raise DataError(f"{len(missing)} image(s) listed in {csv_path} are missing from {image_dir}, "
                        f"e.g. {missing[0]}.jpg")
    return df


def run_training(config: dict) -> dict:
    """Run stratified k-fold training and write the run log. Returns the run record."""
    df = load_training_data(config)
    device = resolve_device(config["device"])
    run = RunLogger(config["output"]["run_dir"], config)
    log.info("run %s on %s, logging to %s", run.run_id, device, run.dir)
    try:
        run.set_environment(environment_info(str(device)))
        run.set_data({
            "csv": config["data"]["csv"],
            "csv_sha256": file_sha256(config["data"]["csv"]),
            "n_images": len(df),
            "n_positive": int(df["target"].sum()),
            "split": "image-level StratifiedKFold(shuffle=True, random_state=seed)",
        })
        n_folds = config["train"]["folds"]
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=config["seed"])
        for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["target"]), start=1):
            log.info("fold %d/%d: %d train, %d val", fold, n_folds, len(train_idx), len(val_idx))
            result = train_fold(fold, df.iloc[train_idx], df.iloc[val_idx],
                                config["data"]["image_dir"], config, device=device)
            run.log_fold(result)
    except BaseException as exc:
        run.fail(exc)
        raise
    summary = run.finish()
    log.info("CV AUC %.4f +/- %.4f over %d folds (run log: %s)",
             summary["auc_mean"], summary["auc_std"], summary["n_folds"], run.dir)
    return run.record


# CLI flag -> dotted config key. Flags left unset keep the config value.
FLAG_KEYS = {
    "csv": "data.csv",
    "image_dir": "data.image_dir",
    "image_size": "data.image_size",
    "model": "model.name",
    "epochs": "train.epochs",
    "batch_size": "train.batch_size",
    "lr": "train.lr",
    "folds": "train.folds",
    "num_workers": "train.num_workers",
    "seed": "seed",
    "device": "device",
    "checkpoint_dir": "output.checkpoint_dir",
    "run_dir": "output.run_dir",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stratified k-fold training for the melanoma classifier.")
    p.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    p.add_argument("--csv")
    p.add_argument("--image-dir")
    p.add_argument("--image-size", type=int)
    p.add_argument("--model", help="timm model name")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--folds", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--checkpoint-dir")
    p.add_argument("--run-dir")
    p.add_argument("--no-pretrained", action="store_true", help="random init, no weight download")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any config key, e.g. --set train.weight_decay=0.01 (repeatable)")
    return p


def config_from_args(args: argparse.Namespace) -> dict:
    overrides = dict(parse_override(item) for item in args.set)
    for flag, key in FLAG_KEYS.items():
        value = getattr(args, flag)
        if value is not None:
            overrides[key] = value
    if args.no_pretrained:
        overrides["model.pretrained"] = False
    return load_config(args.config, overrides)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        config = config_from_args(args)
        run_training(config)
    except (ConfigError, DataError) as exc:
        log.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
