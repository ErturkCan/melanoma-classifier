# Melanoma classification experiments

[![ci](https://github.com/ErturkCan/melanoma-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/ErturkCan/melanoma-classifier/actions/workflows/ci.yml)

A PyTorch pipeline for binary classification of dermoscopic images. It uses a `timm` backbone, a binary classification head, a weighted sampler and stratified cross-validation. There is also an eight-view test-time augmentation helper.

The original research was a Java k-means analysis of melanoma images with Prof. M. Emre Celebi at the University of Central Arkansas (January–March 2024). This PyTorch pipeline is a later, separate experiment.

## Data and setup

Use Python 3.11 or later. Images and checkpoints are not included.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Supply a CSV with `image_name` and `target` columns, where `target` is 0 or 1. Image files must be named `<image_name>.jpg` in the image directory. Each class needs at least as many samples as the number of folds.

```bash
python train.py --csv /path/to/train.csv --image-dir /path/to/images --model efficientnet_b3 --folds 5 --epochs 30
python predict.py --image /path/to/image.jpg --checkpoint models/fold1_best.pth --model efficientnet_b3
```

Use the same model architecture for training and prediction. Training downloads pretrained backbone weights; prediction loads the supplied checkpoint without downloading another backbone.

## Files

- `train.py`: fold training, validation and checkpoint selection by AUC.
- `predict.py`: single-image prediction, with `--no-tta` to disable augmentation.
- `data/`: image loading and train/validation transforms.
- `models/classifier.py`: the binary classifier and a separate probability-averaging ensemble helper.
- `utils/`: binary metrics and test-time augmentation.

Training writes `models/foldN_best.pth` and `cv_results.json`. The ensemble helper is not wired into the training or prediction CLI.

## Evaluation notes

No measured performance result is claimed here without the associated dataset split, checkpoint and run record. The current splitter is image-level: datasets with several images from the same patient need a patient-level split before their validation scores are meaningful. The 0.5 decision threshold is a default, not a calibrated clinical threshold. This is an experimental classifier, not a diagnostic tool.

```bash
python -m unittest discover -s tests -v
```
