# Model card: melanoma-classifier

This card describes the model this repository trains. No trained checkpoint is published with the repository, so the card covers the training recipe and how to evaluate it, not a specific set of weights.

## Not for clinical or diagnostic use

This is a student research project. It must not be used to diagnose, screen, triage or rule out melanoma or any other condition, and its output must not inform decisions about any person's care. It has not been clinically validated, reviewed by a regulator, or tested prospectively. Anyone worried about a skin lesion should see a clinician.

## Model details

- Task: binary classification of a single dermoscopic image, melanoma (1) versus not melanoma (0).
- Architecture: a `timm` backbone (default `efficientnet_b3`, ImageNet initialisation when `model.pretrained: true`) with dropout and one linear output. The output is a logit; the sigmoid gives a probability.
- Input: an RGB image resized to `data.image_size` (default 224) and normalised with ImageNet mean and standard deviation.
- Inference: optional eight-view test-time augmentation (flips and right-angle rotations), averaged in probability space. Labels use a 0.5 threshold by default.
- Formats: PyTorch state dict per fold, and ONNX through `export_onnx.py`.
- Author: Can Erturk. Licence: MIT (code only; data has its own licences).

## Intended use

- Learning and experimentation with imbalanced medical image classification: cross-validation, sampling, test-time augmentation, export and serving.
- Comparing training settings on a public dataset under the same evaluation protocol.

Out of scope: any clinical, consumer or screening use; use on clinical (non-dermoscopic) photos, histology or other image types; use on populations or devices not represented in the training data.

## Data expectations

- A CSV with `image_name` and `target` (0 or 1) and a folder of `<image_name>.jpg` files. Training refuses to start if columns are missing, targets are not 0 or 1, names are duplicated, a class has fewer images than folds, or any listed image is missing.
- Intended source: the ISIC Archive, for example the ISIC 2020 Challenge training set. `scripts/download_isic_subset.py` fetches a small class-balanced subset and records each image's licence and attribution. ISIC images carry per-image Creative Commons licences, much of it non-commercial (CC BY-NC); check the licence of each image before reuse.
- Class balance: melanoma is rare in ISIC 2020 (under 2% of training images). Training oversamples the minority class with a weighted sampler.
- No images, labels or checkpoints are included in this repository.

## Evaluation protocol

- Stratified k-fold cross-validation (`train.folds`, default 5) over images, with the split seeded by `seed`.
- Each fold keeps the epoch with the highest validation ROC AUC. Sensitivity, specificity and the confusion matrix at the configured threshold are logged for that epoch.
- Reported numbers should be the mean and standard deviation of per-fold AUC, plus per-fold sensitivity and specificity, taken from `runs/<run_id>/run.json` and `folds.csv` together with the config and the commit hash stored in the same run.
- The split is image-level. ISIC 2020 contains several images per patient, so image-level folds can put the same patient in both training and validation and overstate scores. A patient-level split (group k-fold on `patient_id`) is needed before any score is taken as an estimate of generalisation.
- Selecting the best epoch on the validation fold makes the fold score optimistic. A held-out test set that plays no part in model selection is needed for an unbiased estimate.

## Results

Not yet reported. No model has been trained and evaluated for this card, and no score is claimed.

To produce results on the public ISIC subset:

```bash
pip install -r requirements.txt
python scripts/download_isic_subset.py --dry-run
python scripts/download_isic_subset.py --per-class 250
python train.py --csv data/isic_subset/train.csv --image-dir data/isic_subset/images --folds 5 --epochs 30
```

The run directory printed at the end contains `run.json` (summary, environment, data hash), `folds.csv` and `history.csv`. A subset of a few hundred images, chosen in API order rather than at random, only checks that the pipeline works; it is not a benchmark.

## Limitations

- Trained and checked only on dermoscopic images; behaviour on phone photos or other devices is unknown.
- Probabilities are not calibrated, and the 0.5 threshold is a default, not a clinically chosen operating point.
- Lesions from rare body sites, unusual subtypes (for example amelanotic or acral melanoma) and images with artefacts such as rulers, ink marks or hair may be underrepresented and poorly handled.
- Image-level cross-validation can leak patient information between folds (see above).
- Deterministic settings make CPU runs repeatable on the same software versions; results can still differ across hardware, library versions and GPU kernels.

## Fairness considerations

- Public dermoscopy datasets, ISIC included, come mostly from lighter-skinned patients in Europe, North America and Australia. Darker skin tones (Fitzpatrick types V and VI) are rare, and most images have no recorded skin type, so performance on darker skin cannot be measured from these data and may be worse.
- Melanoma presents differently across groups; acral lentiginous melanoma, which is relatively more common in people with darker skin, is rare in the training data.
- Age, sex and anatomical site are recorded for many ISIC images. Any evaluation should report metrics broken down by these fields where available, and by skin type if a labelled dataset becomes available, rather than a single pooled number.
- A model that performs well on average can still miss melanomas more often in an underrepresented group. Sensitivity per subgroup matters more than overall AUC here.

## Reproducibility

Every training run writes the resolved config, library versions, device, git commit, SHA-256 of the label CSV and of each fold checkpoint. With the same config, data and software versions, CPU runs give identical checkpoints (covered by `tests/test_training.py`).
