"""Run the classifier on one image or a folder of images and print JSON.

    python predict.py --image lesion.jpg --checkpoint models/fold1_best.pth
    python predict.py --folder images/ --onnx models/fold1.onnx --output preds.json

Exit codes:
    0  every image was scored
    1  unexpected internal error
    2  invalid arguments or input (missing path, unsupported file type, empty folder, bad config)
    3  the model could not be loaded (unreadable or mismatched checkpoint, invalid ONNX file)
    4  one or more images could not be read; the JSON lists them under "errors"
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from data.augmentations import get_val_transforms
from models.classifier import ModelLoadError, load_classifier
from train import resolve_device
from utils.config import ConfigError, load_config
from utils.tta import tta_predict

log = logging.getLogger("predict")

EXIT_OK, EXIT_INTERNAL, EXIT_USAGE, EXIT_MODEL, EXIT_PARTIAL = 0, 1, 2, 3, 4
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class InputError(ValueError):
    """Raised for paths or arguments that cannot be used."""


class OnnxModel:
    """Make an ONNX Runtime session look like the PyTorch model for TTA and batching."""

    def __init__(self, path: str | Path):
        import onnxruntime as ort

        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        try:
            self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise ModelLoadError(f"cannot load ONNX model {path}: {str(exc).splitlines()[0]}") from exc
        meta = self.session.get_modelmeta().custom_metadata_map
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.image_size = shape[-1] if isinstance(shape[-1], int) else None
        self.model_name = meta.get("model_name")

    def eval(self):
        return self

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        out = self.session.run(None, {self.input_name: batch.cpu().numpy().astype(np.float32)})[0]
        return torch.from_numpy(out)


def collect_images(image: str | None, folder: str | None, recursive: bool = False) -> list[Path]:
    if image:
        path = Path(image)
        if not path.exists():
            raise InputError(f"image not found: {path}")
        if not path.is_file():
            raise InputError(f"not a file: {path} (use --folder for directories)")
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise InputError(f"unsupported file type {path.suffix or '(none)'!r} for {path}; "
                             f"expected one of {', '.join(sorted(IMAGE_EXTENSIONS))}")
        return [path]

    root = Path(folder)
    if not root.is_dir():
        raise InputError(f"folder not found: {root}")
    pattern = "**/*" if recursive else "*"
    paths = sorted(p for p in root.glob(pattern)
                   if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise InputError(f"no supported images ({', '.join(sorted(IMAGE_EXTENSIONS))}) in {root}")
    return paths


def load_image(path: Path, transform) -> torch.Tensor:
    try:
        with Image.open(path) as img:
            array = np.array(img.convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as exc:
        raise InputError(f"cannot read image: {exc}") from exc
    return transform(image=array)["image"]


def score_images(model, paths: list[Path], image_size: int, device, use_tta: bool,
                 threshold: float, batch_size: int = 16) -> tuple[list[dict], list[dict]]:
    """Return (results, errors). A bad image is reported and skipped, not fatal."""
    transform = get_val_transforms(image_size)
    results, errors = [], []
    pending: list[tuple[Path, torch.Tensor]] = []

    def record(path: Path, prob: float):
        results.append({"image": str(path), "probability": round(prob, 6),
                        "prediction": "melanoma" if prob >= threshold else "benign"})

    def flush():
        if not pending:
            return
        batch = torch.stack([t for _, t in pending]).to(device)
        with torch.no_grad():
            probs = torch.sigmoid(model(batch)).reshape(-1).cpu().tolist()
        for (path, _), prob in zip(pending, probs, strict=True):
            record(path, prob)
        pending.clear()

    for path in paths:
        try:
            tensor = load_image(path, transform)
        except InputError as exc:
            errors.append({"image": str(path), "error": str(exc)})
            continue
        if use_tta:
            record(path, tta_predict(model, tensor, device))
        else:
            pending.append((path, tensor))
            if len(pending) >= batch_size:
                flush()
    flush()
    order = {str(p): i for i, p in enumerate(paths)}
    results.sort(key=lambda r: order[r["image"]])
    return results, errors


def predict(image_path: str, checkpoint: str, use_tta: bool = True, model_name: str = "efficientnet_b3",
            image_size: int = 224, threshold: float = 0.5) -> dict:
    """Score a single image with a PyTorch checkpoint. Raises on any error."""
    model = load_classifier(checkpoint, model_name)
    tensor = load_image(Path(image_path), get_val_transforms(image_size))
    if use_tta:
        prob = tta_predict(model, tensor, "cpu")
    else:
        with torch.no_grad():
            prob = torch.sigmoid(model(tensor.unsqueeze(0))).item()
    return {"probability": round(prob, 6), "prediction": "melanoma" if prob >= threshold else "benign"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Score dermoscopic images with a trained checkpoint or ONNX model. "
                    "Research use only, not for clinical or diagnostic use.",
        epilog="Exit codes: 0 ok, 1 internal error, 2 bad input, 3 model load failure, "
               "4 some images unreadable.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="a single image file")
    src.add_argument("--folder", help="score every supported image in this folder")
    p.add_argument("--recursive", action="store_true", help="with --folder, include subfolders")
    model = p.add_mutually_exclusive_group()
    model.add_argument("--checkpoint",
                       help="PyTorch state dict from train.py (default: models/fold1_best.pth)")
    model.add_argument("--onnx", help="ONNX model from export_onnx.py")
    p.add_argument("--config", default=None, help="YAML config, e.g. runs/<run_id>/config.yaml")
    p.add_argument("--model", help="timm architecture the checkpoint was trained with")
    p.add_argument("--image-size", type=int)
    p.add_argument("--threshold", type=float, help="probability cut-off for the label")
    p.add_argument("--no-tta", action="store_true", help="single view instead of eight-view TTA")
    p.add_argument("--batch-size", type=int, default=16, help="images per forward pass without TTA")
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], help="PyTorch backend only")
    p.add_argument("--output", help="write JSON here instead of stdout")
    return p


def run(args: argparse.Namespace) -> tuple[dict, int]:
    overrides = {}
    if args.model:
        overrides["model.name"] = args.model
    if args.image_size is not None:
        overrides["data.image_size"] = args.image_size
    if args.threshold is not None:
        overrides["inference.threshold"] = args.threshold
    if args.device:
        overrides["device"] = args.device
    if args.batch_size < 1:
        raise InputError("--batch-size must be at least 1")
    config = load_config(args.config, overrides)
    paths = collect_images(args.image, args.folder, args.recursive)

    use_tta = config["inference"]["tta"] and not args.no_tta
    threshold = config["inference"]["threshold"]
    image_size = config["data"]["image_size"]
    if args.onnx:
        model = OnnxModel(args.onnx)
        device = torch.device("cpu")
        if model.image_size and args.image_size and args.image_size != model.image_size:
            raise InputError(f"--image-size {args.image_size} does not match the ONNX input "
                             f"size {model.image_size}")
        image_size = model.image_size or image_size
        source = {"backend": "onnxruntime", "path": args.onnx,
                  "name": model.model_name or "unknown", "image_size": image_size}
    else:
        checkpoint = args.checkpoint or "models/fold1_best.pth"
        device = resolve_device(config["device"])
        model = load_classifier(checkpoint, config["model"]["name"], device)
        source = {"backend": "pytorch", "path": checkpoint,
                  "name": config["model"]["name"], "image_size": image_size}

    results, errors = score_images(model, paths, image_size, device, use_tta, threshold, args.batch_size)
    report = {
        "model": source,
        "tta": use_tta,
        "threshold": threshold,
        "results": results,
        "errors": errors,
        "summary": {"total": len(paths), "scored": len(results), "failed": len(errors)},
    }
    return report, (EXIT_PARTIAL if errors else EXIT_OK)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        report, code = run(args)
    except (InputError, ConfigError) as exc:
        log.error("%s", exc)
        return EXIT_USAGE
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return EXIT_USAGE
    except ModelLoadError as exc:
        log.error("%s", exc)
        return EXIT_MODEL
    except Exception:
        log.exception("unexpected error")
        return EXIT_INTERNAL

    text = json.dumps(report, indent=2)
    if args.output:
        try:
            Path(args.output).write_text(text + "\n")
        except OSError as exc:
            log.error("cannot write %s: %s", args.output, exc)
            return EXIT_USAGE
    else:
        print(text)
    for err in report["errors"]:
        log.warning("%s: %s", err["image"], err["error"])
    return code


if __name__ == "__main__":
    sys.exit(main())
