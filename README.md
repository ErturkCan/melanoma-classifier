# Melanoma classification experiments

[![ci](https://github.com/ErturkCan/melanoma-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/ErturkCan/melanoma-classifier/actions/workflows/ci.yml)

A PyTorch pipeline for binary classification of dermoscopic images. It uses a `timm` backbone, a binary classification head, a weighted sampler and stratified cross-validation. There is also an eight-view test-time augmentation helper, ONNX export and a batch inference CLI.

The original research was a Java k-means analysis of melanoma images with Prof. M. Emre Celebi at the University of Central Arkansas (January–March 2024). This PyTorch pipeline is a later, separate experiment.

This is not a diagnostic tool. See the [model card](MODEL_CARD.md) for intended use, limitations and fairness considerations.

## Data and setup

Use Python 3.11 or later. Images and checkpoints are not included.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt   # runtime deps plus ONNX, pytest and ruff
```

On Linux without a GPU, add `--extra-index-url https://download.pytorch.org/whl/cpu` to get the smaller CPU build of torch.

Supply a CSV with `image_name` and `target` columns, where `target` is 0 or 1. Image files must be named `<image_name>.jpg` in the image directory. Each class needs at least as many samples as the number of folds. Training checks all of this, and that every listed image exists, before it starts.

To get a small public subset, `scripts/download_isic_subset.py` pulls a class-balanced sample of the ISIC 2020 Challenge training set from the [ISIC Archive API](https://api.isic-archive.com/api/v2/) into `data/isic_subset/` (gitignored). The default 250 images per class is roughly 300 to 600 MB at full resolution; `--variant thumbnail` is a few MB, and `--dry-run` prints the exact size first. ISIC images carry per-image Creative Commons licences, much of it non-commercial (CC BY-NC); the script writes each image's licence and attribution to `metadata.csv`. I have not run the download in this repository.

## Pipeline

Illustrative:

```mermaid
flowchart LR
    A[labels CSV + JPEGs] --> B[validate data]
    B --> C[stratified k-fold]
    C --> D[train fold: weighted sampler, augmentations]
    D --> E[best-AUC checkpoint per fold]
    D --> F[runs/run_id: config, run.json, folds.csv]
    E --> G[export_onnx.py + parity check]
    E --> H[predict.py: image or folder, JSON]
    G --> H
```

## Training, config and reproducibility

All training settings live in `configs/default.yaml`. CLI flags override them, and `--set` reaches any key:

```bash
python train.py --csv /path/to/train.csv --image-dir /path/to/images --model efficientnet_b3 --folds 5 --epochs 30
python train.py --config configs/default.yaml --set train.weight_decay=0.01 --seed 7
```

Unknown keys and invalid values stop the run before training. `model.pretrained: true` downloads ImageNet weights through `timm`; `--no-pretrained` trains from random initialisation without any download.

`utils/seed.py` seeds Python, NumPy and torch and turns on deterministic kernels. Each fold gets its own seed for the sampler, DataLoader workers and the albumentations pipeline (which keeps its own random state). On CPU, two runs with the same config and data produce byte-identical checkpoints; a test checks this.

Each run writes `runs/<run_id>/`:

- `config.yaml`: the resolved config, usable with `--config` to repeat the run
- `run.json`: status, library versions, device, git commit, SHA-256 of the CSV and of each checkpoint, per-fold metrics and the mean and standard deviation of AUC
- `folds.csv`: one row per fold at the selected epoch (AUC, sensitivity, specificity, confusion matrix)
- `history.csv`: one row per fold and epoch

The record is rewritten after every fold, so an interrupted run is marked `running` or `failed` and keeps what finished. Checkpoints go to `models/foldN_best.pth`.

## ONNX export

```bash
python export_onnx.py --checkpoint models/fold1_best.pth --output models/fold1.onnx --config runs/<run_id>/config.yaml
```

The graph has a dynamic batch dimension (input `image`, output `logit`) and stores the model name, input size and checkpoint hash as metadata. After exporting, the script runs random batches through PyTorch and ONNX Runtime and fails if the logits differ by more than `atol=1e-4, rtol=1e-3`.

## Inference CLI

```bash
python predict.py --image lesion.jpg --checkpoint models/fold1_best.pth --model efficientnet_b3
python predict.py --folder images/ --onnx models/fold1.onnx --no-tta --output predictions.json
```

Output is JSON with one entry per image (`probability`, `prediction`), plus `errors` and a summary. Model name, input size, threshold and TTA come from `--config` (for example a run's `config.yaml`) unless set by flags. A folder is scanned for `.jpg`, `.jpeg`, `.png`, `.bmp` and `.tif`; `--recursive` includes subfolders. An unreadable image is listed under `errors` and the rest of the batch still runs.

| Exit code | Meaning |
| --- | --- |
| 0 | every image scored |
| 1 | unexpected internal error |
| 2 | bad input: missing path, unsupported file type, empty folder, invalid config |
| 3 | model could not be loaded: unreadable or mismatched checkpoint, invalid ONNX file |
| 4 | some images could not be read; see `errors` |

The 0.5 threshold is a default, not a calibrated clinical threshold.

### Docker (CPU)

```bash
docker build -t melanoma-classifier .
docker run --rm -v "$PWD/models:/models:ro" -v "$PWD/images:/images:ro" \
    melanoma-classifier --folder /images --onnx /models/fold1.onnx
```

The image runs `predict.py` as a non-root user. Checkpoints and images are mounted at run time, not copied in. It is about 2 GB, mostly the CPU build of torch.

## Tests

```bash
ruff check .
pytest -q
```

CI runs the same two commands on Python 3.11 and 3.12, CPU only. Tests use synthetic images in a temp directory and a `resnet18` built with `pretrained=False`, so nothing is downloaded. They cover the dataset and transforms, a one-epoch training run with its run log, same-seed reproducibility, metrics against hand-computed values, TTA views, ONNX parity and the CLI exit codes.

## Files

- `train.py`: data checks, fold training, checkpoint selection by AUC, run log.
- `predict.py`: single-image and folder inference with JSON output.
- `export_onnx.py`: ONNX export and parity check.
- `configs/default.yaml`: training and inference settings.
- `data/`: image loading, label checks and train/validation transforms.
- `models/classifier.py`: the binary classifier, checkpoint loading and a separate probability-averaging ensemble helper.
- `utils/`: config loading, seeding, run log, binary metrics and test-time augmentation.
- `scripts/download_isic_subset.py`: optional ISIC subset download.

The ensemble helper is not wired into the training or prediction CLI.

## Evaluation notes

One measured run on a balanced 500-image ISIC 2020 subset (EfficientNet-B0, 5 folds, 8 epochs) reached a mean validation AUC of 0.946 ± 0.011, with sensitivity 0.88 and specificity 0.84 at the 0.5 threshold. The [model card](MODEL_CARD.md#results) has the per-fold table, the run ID and why these numbers are optimistic: balanced classes, an image-level split and epoch selection on the validation fold. The current splitter is image-level: datasets with several images from the same patient need a patient-level split before their validation scores are meaningful. The 0.5 decision threshold is a default, not a calibrated clinical threshold. This is an experimental classifier, not a diagnostic tool.
