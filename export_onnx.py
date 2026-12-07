"""Export a trained fold checkpoint to ONNX and check it against PyTorch.

    python export_onnx.py --checkpoint models/fold1_best.pth --output models/fold1.onnx

The graph takes a normalised float32 batch named ``image`` with shape
(batch, 3, size, size) and returns raw logits named ``logit`` with shape
(batch, 1); apply a sigmoid for probabilities. The batch dimension is dynamic,
which the eight-view TTA in predict.py relies on.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

from models.classifier import ModelLoadError, load_classifier
from utils.config import ConfigError, load_config
from utils.runlog import file_sha256

log = logging.getLogger("export_onnx")

INPUT_NAME = "image"
OUTPUT_NAME = "logit"
DEFAULT_OPSET = 18


class ParityError(AssertionError):
    """ONNX Runtime output differs from PyTorch beyond the tolerance."""


def export_onnx(model: torch.nn.Module, output: str | Path, image_size: int,
                opset: int = DEFAULT_OPSET, metadata: dict | None = None) -> Path:
    import onnx

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    example = torch.randn(2, 3, image_size, image_size)
    batch = torch.export.Dim("batch", min=1, max=1024)
    torch.onnx.export(
        model, (example,), str(output),
        input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
        dynamic_shapes={"x": {0: batch}},
        opset_version=opset, external_data=False, verbose=False,
    )
    if metadata:
        proto = onnx.load(str(output))
        onnx.helper.set_model_props(proto, {k: str(v) for k, v in metadata.items()})
        onnx.save(proto, str(output))
    onnx.checker.check_model(str(output))
    return output


def check_parity(model: torch.nn.Module, onnx_path: str | Path, image_size: int,
                 batch_sizes=(1, 3), atol: float = 1e-4, rtol: float = 1e-3, seed: int = 0) -> float:
    """Run random inputs through PyTorch and ONNX Runtime and compare logits.

    Returns the largest absolute difference and raises ParityError if any
    output falls outside ``atol + rtol * |expected|``.
    """
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    model = model.cpu().eval()
    generator = torch.Generator().manual_seed(seed)
    worst = 0.0
    for n in batch_sizes:
        x = torch.randn(n, 3, image_size, image_size, generator=generator)
        with torch.no_grad():
            expected = model(x).numpy()
        actual = session.run([OUTPUT_NAME], {INPUT_NAME: x.numpy()})[0]
        if actual.shape != expected.shape:
            raise ParityError(f"batch {n}: ONNX shape {actual.shape} != PyTorch shape {expected.shape}")
        worst = max(worst, float(np.max(np.abs(actual - expected))))
        if not np.allclose(actual, expected, atol=atol, rtol=rtol):
            raise ParityError(f"batch {n}: max abs difference {worst:.3g} exceeds atol={atol}, rtol={rtol}")
    return worst


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Export a fold checkpoint to ONNX.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True, help="path of the .onnx file to write")
    p.add_argument("--config", default=None, help="YAML config for model name and image size")
    p.add_argument("--model", help="timm model name (overrides the config)")
    p.add_argument("--image-size", type=int, help="input size (overrides the config)")
    p.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    p.add_argument("--skip-check", action="store_true", help="do not compare against ONNX Runtime")
    args = p.parse_args(argv)

    try:
        overrides = {}
        if args.model:
            overrides["model.name"] = args.model
        if args.image_size:
            overrides["data.image_size"] = args.image_size
        config = load_config(args.config, overrides)
        model_name, image_size = config["model"]["name"], config["data"]["image_size"]
        model = load_classifier(args.checkpoint, model_name)
    except (ConfigError, FileNotFoundError, ModelLoadError) as exc:
        log.error("%s", exc)
        return 2

    metadata = {
        "model_name": model_name,
        "image_size": image_size,
        "threshold": config["inference"]["threshold"],
        "source_checkpoint_sha256": file_sha256(args.checkpoint),
        "torch_version": torch.__version__,
    }
    path = export_onnx(model, args.output, image_size, args.opset, metadata)
    log.info("wrote %s (%.1f MB)", path, path.stat().st_size / 1e6)
    if not args.skip_check:
        try:
            diff = check_parity(model, path, image_size)
        except ParityError as exc:
            log.error("parity check failed: %s", exc)
            return 1
        log.info("ONNX Runtime matches PyTorch, max abs logit difference %.2e", diff)
    return 0


if __name__ == "__main__":
    sys.exit(main())
