"""Per-run record of config, environment and per-fold metrics.

Each training run gets ``<run_dir>/<run_id>/`` with:

- ``config.yaml``: the resolved config (file values plus CLI overrides)
- ``run.json``: status, environment, data fingerprint, per-fold results and summary
- ``folds.csv``: one row per fold with the metrics at the selected epoch
- ``history.csv``: one row per fold and epoch

Files are rewritten after every fold, so an interrupted run still leaves a
usable record with ``status`` set to ``running`` or ``failed``.
"""

import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from utils.config import REPO_ROOT, dump_config

FOLD_COLUMNS = [
    "fold", "best_epoch", "best_auc", "sensitivity", "specificity",
    "tp", "tn", "fp", "fn", "train_loss", "n_train", "n_val", "seconds", "checkpoint",
]
HISTORY_COLUMNS = ["fold", "epoch", "train_loss", "auc", "sensitivity", "specificity", "lr"]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def environment_info(device: str) -> dict:
    import albumentations
    import timm
    import torch

    status = _git("status", "--porcelain")
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "albumentations": albumentations.__version__,
        "numpy": np.__version__,
        "device": device,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
    }


class RunLogger:
    def __init__(self, root: str | Path, config: dict, run_id: str | None = None):
        if run_id is None:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            run_id = f"{stamp}-{config['model']['name']}-seed{config['seed']}"
        Path(root).mkdir(parents=True, exist_ok=True)
        base, n = run_id, 1
        while (Path(root) / run_id).exists():
            n += 1
            run_id = f"{base}-{n}"
        self.run_id = run_id
        self.dir = Path(root) / run_id
        self.dir.mkdir()
        self.record = {
            "run_id": run_id,
            "status": "running",
            "started_at": _now(),
            "finished_at": None,
            "config": config,
            "environment": None,
            "data": None,
            "folds": [],
            "summary": None,
            "error": None,
        }
        dump_config(config, self.dir / "config.yaml")
        self._write()

    def set_environment(self, info: dict) -> None:
        self.record["environment"] = info
        self._write()

    def set_data(self, info: dict) -> None:
        self.record["data"] = info
        self._write()

    def log_fold(self, result: dict) -> None:
        self.record["folds"].append(result)
        self._write()

    def finish(self) -> dict:
        aucs = [f["best_auc"] for f in self.record["folds"]]
        self.record["summary"] = {
            "n_folds": len(aucs),
            "auc_mean": round(float(np.mean(aucs)), 4),
            "auc_std": round(float(np.std(aucs)), 4),
        }
        self.record["status"] = "completed"
        self.record["finished_at"] = _now()
        self._write()
        return self.record["summary"]

    def fail(self, error: BaseException) -> None:
        self.record["status"] = "failed"
        self.record["error"] = f"{type(error).__name__}: {error}"
        self.record["finished_at"] = _now()
        self._write()

    def _write(self) -> None:
        tmp = self.dir / "run.json.tmp"
        tmp.write_text(json.dumps(self.record, indent=2))
        tmp.replace(self.dir / "run.json")

        with open(self.dir / "folds.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FOLD_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.record["folds"])

        with open(self.dir / "history.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=HISTORY_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for fold in self.record["folds"]:
                for row in fold.get("history", []):
                    writer.writerow({"fold": fold["fold"], **row})
