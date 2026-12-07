"""Download a small, class-balanced subset of the ISIC 2020 Challenge training images.

Source: ISIC Archive API, https://api.isic-archive.com/api/v2/ (collection 70,
"Challenge 2020: Training"). Images are served from the archive's public S3
bucket. When I checked the collection it held 584 images with
diagnosis_1 = Malignant and 32,539 with diagnosis_1 = Benign; the counts may change.

Size: full-resolution JPEGs are usually 0.5 to 1.5 MB each, so the default
250 + 250 images is roughly 300 to 600 MB. --variant thumbnail fetches the
256 px thumbnails instead (roughly 5 to 10 MB in total). Use --dry-run first
to print the exact byte count without downloading any images.

Licence: each image carries its own licence in the API (copyright_license,
for example CC-0, CC-BY or CC-BY-NC) plus an attribution string. Both are
written to metadata.csv. The ISIC 2020 challenge dataset as a whole is
published for non-commercial research under CC BY-NC 4.0, as far as I know;
check https://challenge.isic-archive.com/data/ and the per-image licence
before any reuse. Cite: Rotemberg et al., "A patient-centric dataset of images
and metadata for identifying melanomas using clinical context", Scientific
Data 8, 34 (2021), https://doi.org/10.34970/2020-ds01.

Output (default data/isic_subset/):
    images/<isic_id>.jpg
    train.csv      image_name,target   (target 1 = diagnosis_1 Malignant)
    metadata.csv   licence, attribution, diagnosis and file details per image

The images are the first N per class in API order, not a random sample, and
several images can come from the same patient. Treat any score from this
subset as a pipeline check, not a measure of model quality.

Usage:
    python scripts/download_isic_subset.py --dry-run
    python scripts/download_isic_subset.py --per-class 250
    python train.py --csv data/isic_subset/train.csv --image-dir data/isic_subset/images
"""

import argparse
import csv
import io
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

API = "https://api.isic-archive.com/api/v2/images/search/"
USER_AGENT = "melanoma-classifier-subset-download/1.0"
CLASSES = {1: "diagnosis_1:Malignant", 0: "diagnosis_1:Benign"}
METADATA_COLUMNS = [
    "isic_id", "target", "diagnosis_1", "diagnosis_3", "copyright_license", "attribution",
    "patient_id", "lesion_id", "url", "bytes",
]


def http_get(url: str, timeout: float = 60, retries: int = 4) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            status = getattr(exc, "code", None)
            if status is not None and 400 <= status < 500 and status != 429:
                raise
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"  retrying in {wait}s after: {exc}", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def search(query: str, collection: int, limit: int, page_size: int = 100):
    """Yield up to ``limit`` image records matching ``query`` in ``collection``."""
    params = {"query": query, "collections": str(collection), "limit": str(min(page_size, limit))}
    url = f"{API}?{urllib.parse.urlencode(params)}"
    seen = 0
    while url and seen < limit:
        page = json.loads(http_get(url))
        for record in page.get("results", []):
            yield record
            seen += 1
            if seen >= limit:
                return
        url = page.get("next")


def to_row(record: dict, target: int, variant: str) -> dict:
    clinical = record.get("metadata", {}).get("clinical", {})
    file_info = record["files"]["full" if variant == "full" else "thumbnail_256"]
    return {
        "isic_id": record["isic_id"],
        "target": target,
        "diagnosis_1": clinical.get("diagnosis_1", ""),
        "diagnosis_3": clinical.get("diagnosis_3", ""),
        "copyright_license": record.get("copyright_license", ""),
        "attribution": record.get("attribution", ""),
        "patient_id": clinical.get("patient_id", ""),
        "lesion_id": clinical.get("lesion_id", ""),
        "url": file_info["url"],
        "bytes": int(file_info.get("size") or 0),
    }


def is_valid_image(data: bytes) -> bool:
    """True if the bytes decode as an image. Pillow's verify() checks structure without a full decode."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        return True
    except (OSError, SyntaxError, ValueError):
        return False


def download(row: dict, image_dir: Path) -> bool:
    """Fetch one image atomically. Returns False if a valid copy already exists.

    The archive's reported file size can differ slightly from the bytes served (the
    served JPEG carries a few extra kilobytes of metadata), so a download is accepted
    when it decodes as an image rather than when the byte count matches.
    """
    target = image_dir / f"{row['isic_id']}.jpg"
    if target.is_file() and is_valid_image(target.read_bytes()):
        return False
    data = http_get(row["url"])
    if not is_valid_image(data):
        raise OSError(f"{row['isic_id']}: response is not a valid image ({len(data)} bytes)")
    partial = target.with_suffix(".jpg.part")
    partial.write_bytes(data)
    partial.replace(target)
    return True


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default="data/isic_subset")
    p.add_argument("--per-class", type=int, default=250, help="images per class (default 250)")
    p.add_argument("--collection", type=int, default=70, help="ISIC collection id (70 = 2020 training)")
    p.add_argument("--variant", choices=["full", "thumbnail"], default="full")
    p.add_argument("--dry-run", action="store_true", help="query metadata only and print the size")
    args = p.parse_args(argv)
    if args.per_class < 1:
        p.error("--per-class must be at least 1")

    rows = []
    for target, query in CLASSES.items():
        found = [to_row(r, target, args.variant) for r in search(query, args.collection, args.per_class)]
        print(f"class {target} ({query}): {len(found)} image(s)")
        if len(found) < args.per_class:
            print(f"  warning: asked for {args.per_class}", file=sys.stderr)
        rows.extend(found)

    total = sum(r["bytes"] for r in rows)
    licences = sorted({r["copyright_license"] for r in rows})
    print(f"{len(rows)} images, {total / 1e6:.1f} MB ({args.variant}); licences: {', '.join(licences)}")
    if args.dry_run:
        return 0

    out = Path(args.out)
    image_dir = out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, row in enumerate(rows, start=1):
        try:
            fetched = download(row, image_dir)
        except (OSError, urllib.error.URLError) as exc:
            failed.append(row["isic_id"])
            print(f"  failed {row['isic_id']}: {exc}", file=sys.stderr)
            continue
        if fetched and i % 25 == 0:
            print(f"  {i}/{len(rows)}")

    kept = [r for r in rows if r["isic_id"] not in failed]
    write_csv(out / "train.csv", [{"image_name": r["isic_id"], "target": r["target"]} for r in kept],
              ["image_name", "target"])
    write_csv(out / "metadata.csv", kept, METADATA_COLUMNS)
    print(f"wrote {out / 'train.csv'} ({len(kept)} rows) and {out / 'metadata.csv'}")
    if failed:
        print(f"{len(failed)} download(s) failed; rerun to retry them", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
