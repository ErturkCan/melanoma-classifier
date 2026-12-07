"""Load the YAML config and apply command-line overrides.

The config is a nested dict. Overrides use dotted keys such as ``train.lr`` and
must name a key that already exists in the file, so a typo fails loudly instead
of being ignored.
"""

import copy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
DEVICES = ("auto", "cpu", "cuda", "mps")


class ConfigError(ValueError):
    """Raised for unreadable config files and invalid values."""


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        config = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"could not parse {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")

    config = apply_overrides(config, overrides or {})
    validate_config(config)
    return config


def parse_override(text: str) -> tuple[str, Any]:
    """Parse ``key=value`` from ``--set``. The value is read as YAML."""
    key, sep, raw = text.partition("=")
    if not sep or not key.strip():
        raise ConfigError(f"override must look like key=value, got {text!r}")
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"could not parse value in {text!r}: {exc}") from exc
    return key.strip(), value


def apply_overrides(config: dict, overrides: dict[str, Any]) -> dict:
    config = copy.deepcopy(config)
    for dotted, value in overrides.items():
        *parents, leaf = dotted.split(".")
        node = config
        for part in parents:
            if not isinstance(node.get(part), dict):
                raise ConfigError(f"unknown config key: {dotted}")
            node = node[part]
        if leaf not in node:
            raise ConfigError(f"unknown config key: {dotted}")
        node[leaf] = _coerce(dotted, value, node[leaf])
    return config


def _coerce(key: str, value: Any, current: Any) -> Any:
    """Match the type of the value already in the config."""
    if value is None or current is None or isinstance(current, dict):
        return value
    try:
        if isinstance(current, bool):
            if isinstance(value, bool):
                return value
            raise ValueError
        if isinstance(current, int):
            if isinstance(value, bool) or float(value) != int(float(value)):
                raise ValueError
            return int(float(value))
        if isinstance(current, float):
            if isinstance(value, bool):
                raise ValueError
            return float(value)  # YAML reads "1e-4" as a string
        if isinstance(current, str):
            return str(value)
    except (TypeError, ValueError):
        raise ConfigError(
            f"{key} expects {type(current).__name__}, got {value!r}"
        ) from None
    return value


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_config(config: dict) -> None:
    def get(dotted: str):
        node = config
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                raise ConfigError(f"missing config key: {dotted}")
            node = node[part]
        return node

    checks = [
        ("seed", lambda v: _is_int(v) and v >= 0, "a non-negative integer"),
        ("deterministic", lambda v: isinstance(v, bool), "true or false"),
        ("device", lambda v: v in DEVICES, f"one of {', '.join(DEVICES)}"),
        ("data.csv", lambda v: isinstance(v, str) and v, "a path"),
        ("data.image_dir", lambda v: isinstance(v, str) and v, "a path"),
        ("data.image_size", lambda v: _is_int(v) and v >= 32, "an integer of at least 32"),
        ("model.name", lambda v: isinstance(v, str) and v, "a timm model name"),
        ("model.pretrained", lambda v: isinstance(v, bool), "true or false"),
        ("model.dropout", lambda v: _is_number(v) and 0 <= v < 1, "in [0, 1)"),
        ("train.folds", lambda v: _is_int(v) and v >= 2, "an integer of at least 2"),
        ("train.epochs", lambda v: _is_int(v) and v >= 1, "a positive integer"),
        ("train.batch_size", lambda v: _is_int(v) and v >= 1, "a positive integer"),
        ("train.lr", lambda v: _is_number(v) and v > 0, "a positive number"),
        ("train.weight_decay", lambda v: _is_number(v) and v >= 0, "a non-negative number"),
        ("train.num_workers", lambda v: _is_int(v) and v >= 0, "a non-negative integer"),
        ("inference.threshold", lambda v: _is_number(v) and 0 <= v <= 1, "in [0, 1]"),
        ("inference.tta", lambda v: isinstance(v, bool), "true or false"),
        ("output.checkpoint_dir", lambda v: isinstance(v, str) and v, "a path"),
        ("output.run_dir", lambda v: isinstance(v, str) and v, "a path"),
    ]
    for key, ok, expected in checks:
        value = get(key)
        if not ok(value):
            raise ConfigError(f"{key} must be {expected}, got {value!r}")


def dump_config(config: dict, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(config, sort_keys=False))
