"""Offline checks for the ISIC download script. Nothing here touches the network."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "download_isic_subset.py"
spec = importlib.util.spec_from_file_location("download_isic_subset", SCRIPT)
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)

RECORD = {
    "isic_id": "ISIC_0000001",
    "copyright_license": "CC-BY-NC",
    "attribution": "Example attribution",
    "files": {
        "full": {"url": "https://example.invalid/full.jpg", "size": 5},
        "thumbnail_256": {"url": "https://example.invalid/thumb.jpg", "size": 3},
    },
    "metadata": {"clinical": {"diagnosis_1": "Malignant", "diagnosis_3": "Melanoma Invasive"}},
}


@pytest.mark.parametrize("variant,url,size", [("full", "full.jpg", 5), ("thumbnail", "thumb.jpg", 3)])
def test_record_to_row(variant, url, size):
    row = dl.to_row(RECORD, 1, variant)
    assert row["isic_id"] == "ISIC_0000001" and row["target"] == 1
    assert row["copyright_license"] == "CC-BY-NC"
    assert row["url"].endswith(url) and row["bytes"] == size


def _jpeg_bytes() -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (200, 120, 90)).save(buf, format="JPEG")
    return buf.getvalue()


def test_existing_valid_file_is_not_downloaded_again(tmp_path, monkeypatch):
    row = dl.to_row(RECORD, 1, "full")
    (tmp_path / "ISIC_0000001.jpg").write_bytes(_jpeg_bytes())
    monkeypatch.setattr(dl, "http_get", lambda url: pytest.fail("should not fetch"))
    assert dl.download(row, tmp_path) is False


def test_valid_image_with_different_size_is_accepted(tmp_path, monkeypatch):
    # The archive's reported size and the served bytes can differ; a valid image is kept.
    row = dl.to_row(RECORD, 1, "full")
    data = _jpeg_bytes()
    assert len(data) != row["bytes"]
    monkeypatch.setattr(dl, "http_get", lambda url: data)
    assert dl.download(row, tmp_path) is True
    assert (tmp_path / "ISIC_0000001.jpg").read_bytes() == data


def test_corrupt_download_is_rejected(tmp_path, monkeypatch):
    row = dl.to_row(RECORD, 1, "full")
    monkeypatch.setattr(dl, "http_get", lambda url: b"123")
    with pytest.raises(OSError, match="not a valid image"):
        dl.download(row, tmp_path)
    assert not any(tmp_path.iterdir())
