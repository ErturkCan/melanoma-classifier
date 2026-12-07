from pathlib import Path

import timm
import torch
import torch.nn as nn


class ModelLoadError(RuntimeError):
    """Raised when a checkpoint cannot be read or does not fit the requested model."""


class MelanomaClassifier(nn.Module):
    def __init__(self, model_name: str = "efficientnet_b3", pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        # Load pretrained backbone without the classification head
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.dropout = nn.Dropout(dropout)
        # Binary output: sigmoid is applied in the loss function (BCEWithLogitsLoss)
        self.head = nn.Linear(self.backbone.num_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        features = self.dropout(features)
        return self.head(features)


def load_classifier(checkpoint: str | Path, model_name: str, device="cpu") -> nn.Module:
    """Build ``model_name`` without downloading weights and load a training checkpoint into it."""
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    try:
        model = MelanomaClassifier(model_name, pretrained=False)
    except RuntimeError as exc:  # timm raises RuntimeError for unknown names
        raise ModelLoadError(f"cannot build model {model_name!r}: {exc}") from exc
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise ModelLoadError(f"cannot read checkpoint {path}: {reason}") from exc
    try:
        model.load_state_dict(state)
    except (RuntimeError, TypeError, AttributeError) as exc:
        raise ModelLoadError(
            f"checkpoint {path} does not match model {model_name!r}; "
            "use the architecture the checkpoint was trained with"
        ) from exc
    return model.to(device).eval()


class EnsembleClassifier(nn.Module):
    """Average predictions from multiple trained models."""
    def __init__(self, models: list):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = [torch.sigmoid(m(x)) for m in self.models]
        return torch.stack(outputs).mean(dim=0)
