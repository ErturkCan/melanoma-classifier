import torch


def tta_views(image_tensor: torch.Tensor) -> torch.Tensor:
    """Return the eight flips and right-angle rotations of a (C, H, W) image as (8, C, H, W).

    These are the eight symmetries of a square, so no interpolation is involved.
    Rotations are counter-clockwise, matching torchvision's ``rotate``.
    """
    if image_tensor.dim() != 3:
        raise ValueError(f"expected a (C, H, W) tensor, got shape {tuple(image_tensor.shape)}")
    h, w = (-2, -1)
    r90 = torch.rot90(image_tensor, 1, dims=(h, w))
    return torch.stack([
        image_tensor,
        torch.flip(image_tensor, dims=(w,)),         # horizontal flip
        torch.flip(image_tensor, dims=(h,)),         # vertical flip
        r90,
        torch.rot90(image_tensor, 2, dims=(h, w)),
        torch.rot90(image_tensor, 3, dims=(h, w)),
        torch.flip(r90, dims=(w,)),                  # hflip of the 90 degree rotation
        torch.flip(r90, dims=(h,)),                  # vflip of the 90 degree rotation
    ])


def tta_predict(model, image_tensor: torch.Tensor, device) -> float:
    """
    Test-time augmentation: average predictions over 8 augmented views.
    Returns the mean predicted probability; any benefit needs measurement.
    """
    model.eval()
    batch = tta_views(image_tensor).to(device)
    with torch.no_grad():
        logits = model(batch)
        probs = torch.sigmoid(logits).reshape(-1)
    return probs.mean().item()
