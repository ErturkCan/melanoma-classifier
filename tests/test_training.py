import csv
import json
import random

import numpy as np
import pytest
import torch
from conftest import TEST_IMAGE_SIZE, TEST_MODEL

import train
from utils.config import ConfigError, load_config, parse_override
from utils.seed import seed_everything


def smoke_config(data, root, **extra):
    overrides = {
        "data.csv": str(data["csv"]),
        "data.image_dir": str(data["image_dir"]),
        "data.image_size": TEST_IMAGE_SIZE,
        "model.name": TEST_MODEL,
        "model.pretrained": False,
        "train.folds": 2,
        "train.epochs": 1,
        "train.batch_size": 4,
        "train.num_workers": 0,
        "device": "cpu",
        "output.checkpoint_dir": str(root / "checkpoints"),
        "output.run_dir": str(root / "runs"),
    }
    overrides.update(extra)
    return load_config(overrides=overrides)


def test_default_config_loads_and_validates():
    config = load_config()
    assert config["train"]["folds"] >= 2
    assert config["inference"]["threshold"] == 0.5


def test_overrides_are_typed_and_checked():
    key, value = parse_override("train.lr=3e-4")
    config = load_config(overrides={key: value, "train.epochs": "2"})
    assert config["train"]["lr"] == pytest.approx(3e-4)
    assert config["train"]["epochs"] == 2

    with pytest.raises(ConfigError, match="unknown config key"):
        load_config(overrides={"train.learning_rate": 0.1})
    with pytest.raises(ConfigError, match="train.folds"):
        load_config(overrides={"train.folds": 1})
    with pytest.raises(ConfigError, match="expects int"):
        load_config(overrides={"train.epochs": 1.5})
    with pytest.raises(ConfigError, match="key=value"):
        parse_override("train.lr")


def test_seed_everything_repeats_python_numpy_and_torch():
    def draw():
        return random.random(), np.random.rand(), torch.rand(3)

    seed_everything(7)
    a = draw()
    seed_everything(7)
    b = draw()
    assert a[0] == b[0] and a[1] == b[1] and torch.equal(a[2], b[2])
    assert torch.are_deterministic_algorithms_enabled()


def test_one_epoch_smoke_run_writes_run_log(synthetic_data, tmp_path):
    record = train.run_training(smoke_config(synthetic_data, tmp_path))

    assert record["status"] == "completed"
    assert [f["fold"] for f in record["folds"]] == [1, 2]
    for fold in record["folds"]:
        assert 0 <= fold["best_auc"] <= 1
        assert fold["n_train"] + fold["n_val"] == len(synthetic_data["df"])
        assert (tmp_path / "checkpoints" / f"fold{fold['fold']}_best.pth").is_file()

    run_dir = next((tmp_path / "runs").iterdir())
    saved = json.loads((run_dir / "run.json").read_text())
    assert saved["summary"]["n_folds"] == 2
    assert saved["data"]["n_images"] == 8
    assert saved["environment"]["torch"] == torch.__version__
    assert (run_dir / "config.yaml").is_file()
    with open(run_dir / "folds.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["fold"] for r in rows] == ["1", "2"]
    with open(run_dir / "history.csv") as fh:
        assert len(list(csv.DictReader(fh))) == 2  # 2 folds x 1 epoch


def test_same_seed_gives_identical_runs(synthetic_data, tmp_path):
    first = train.run_training(smoke_config(synthetic_data, tmp_path / "a"))
    second = train.run_training(smoke_config(synthetic_data, tmp_path / "b"))
    for a, b in zip(first["folds"], second["folds"], strict=True):
        assert a["history"] == b["history"]
        assert a["checkpoint_sha256"] == b["checkpoint_sha256"]

    other = train.run_training(smoke_config(synthetic_data, tmp_path / "c", seed=43))
    def hashes(record):
        return [f["checkpoint_sha256"] for f in record["folds"]]

    assert hashes(other) != hashes(first)


def test_fold_seeds_do_not_collide_across_base_seeds():
    seeds = {train.fold_seed_for(seed, fold) for seed in range(50) for fold in range(1, 11)}
    assert len(seeds) == 500


def test_cli_overrides_and_exit_code_on_bad_data(synthetic_data, tmp_path):
    (synthetic_data["image_dir"] / "synthetic_1_0.jpg").unlink()
    code = train.main([
        "--csv", str(synthetic_data["csv"]), "--image-dir", str(synthetic_data["image_dir"]),
        "--no-pretrained", "--model", TEST_MODEL, "--folds", "2", "--epochs", "1",
        "--run-dir", str(tmp_path / "runs"),
    ])
    assert code == 2
    assert not (tmp_path / "runs").exists()  # fails before a run directory is created


def test_cli_rejects_unknown_override():
    assert train.main(["--set", "train.not_a_key=1"]) == 2
