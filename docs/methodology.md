# Methodology

This document describes the dataset, preprocessing, augmentation, experimental scenarios, and evaluation protocol used by SIGNIFY. The project does not perform training at runtime; all reported classification results come from the saved `.keras` models and the existing evaluation split.

## 1. Dataset Source

SIGNIFY uses the **German Traffic Sign Recognition Benchmark (GTSRB)** obtained from Kaggle through the `kagglehub` dataset identifier:

```text
meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
```

The download notebook is [`download_dataset.ipynb`](../download_dataset.ipynb). The project selects images from the GTSRB `Train` directory and creates its own stratified training, validation, and testing splits.

## 2. Class Selection

Only three GTSRB classes are used. The original GTSRB class identifiers are mapped to zero-based model labels as follows:

| GTSRB Class ID | Label | Model Label | Total Images |
|---:|---|---|---:|
| 1 | Speed Limit 30 km/h | 0 | 2,220 |
| 2 | Speed Limit 50 km/h | 1 | 2,250 |
| 13 | Yield | 2 | 2,160 |
| | **Total** | | **6,630** |

The selection is implemented in [`02_data_preprocessing.ipynb`](../notebooks/src/02_data_preprocessing.ipynb) with `selected_classes = [1, 2, 13]` and `CLASS_MAPPING = {1: 0, 2: 1, 13: 2}`.

## 3. Dataset Splits

The 6,630 selected images are split using `scikit-learn`'s `train_test_split` with stratification and `random_state=42`:

1. 70% training and 30% temporary set.
2. The temporary set is divided equally into validation and testing (15% each).

| Split | Total | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|---:|
| Training | 4,641 | 1,554 | 1,575 | 1,512 |
| Validation | 994 | 333 | 337 | 324 |
| Testing | 995 | 333 | 338 | 324 |
| **Total** | **6,630** | **2,220** | **2,250** | **2,160** |

The preprocessing notebook checks that there is no overlap between the three splits and that all referenced image files exist. The split manifests are generated locally in `dataset/processed/train.csv`, `validation.csv`, and `test.csv`; they are excluded from Git because they contain local dataset paths.

## 4. Preprocessing

All four models use the preprocessing pipeline verified in [`02_data_preprocessing.ipynb`](../notebooks/src/02_data_preprocessing.ipynb), [`03_custom_cnn.ipynb`](../notebooks/src/03_custom_cnn.ipynb), and [`04_mobilenetv2.ipynb`](../notebooks/src/04_mobilenetv2.ipynb):

1. Open the image and convert it to RGB.
2. Resize to `96 × 96` pixels using `PIL.Image.Resampling.LANCZOS`.
3. Convert to a `float32` NumPy array.
4. Normalize pixels with `image / 255.0`, producing values in `[0, 1]`.

The model input shape is `(96, 96, 3)`.

### MobileNetV2 preprocessing note

The saved MobileNetV2 models already contain an internal preprocessing layer:

```python
x = layers.Lambda(preprocess_input)(inputs * 255.0)
```

The API therefore sends normalized `[0, 1]` images and does **not** call `mobilenet_v2.preprocess_input` again. This avoids double preprocessing.

## 5. Data Augmentation

Augmentation is applied **only to the training split** using `ImageDataGenerator`:

| Parameter | Value |
|---|---:|
| `rotation_range` | 8 degrees |
| `width_shift_range` | 0.08 |
| `height_shift_range` | 0.08 |
| `zoom_range` | 0.10 |
| `fill_mode` | `nearest` |

Validation and testing images are not augmented. The same augmentation configuration is used for the Custom CNN Augmented and MobileNetV2 Augmented experiments.

## 6. Experimental Scenarios

Four experiments compare two architectures and two data scenarios:

| Experiment | Architecture | Training Data | Augmentation | Model File |
|---|---|---|---|---|
| E1 | Custom CNN | Original | No | `custom_cnn_original.keras` |
| E2 | Custom CNN | Augmented | Yes | `custom_cnn_augmented.keras` |
| E3 | MobileNetV2 | Original | No | `mobilenetv2_original.keras` |
| E4 | MobileNetV2 | Augmented | Yes | `mobilenetv2_augmented.keras` |

The Custom CNN is trained from scratch. The MobileNetV2 experiments use ImageNet-pretrained weights with the convolutional base frozen and a new classification head trained on the three target classes.

## 7. Training Configuration

The training configuration found in the notebooks is:

| Setting | Custom CNN | MobileNetV2 |
|---|---|---|
| Optimizer | Adam, learning rate `0.001` | Adam, learning rate `0.001` |
| Loss | Sparse categorical cross-entropy | Sparse categorical cross-entropy |
| Batch size | 32 | 32 |
| Maximum epochs | 30 | 30 |
| Early stopping | `val_loss`, patience 7, restore best weights | Same |
| Learning-rate reduction | `val_loss`, factor 0.5, patience 3, min `1e-5` | Same |
| Checkpoint | Best `val_loss` | Best `val_loss` |

The recorded histories in the dashboard contain 29 epochs for Custom CNN Original, 20 for Custom CNN Augmented, 27 for MobileNetV2 Original, and 21 for MobileNetV2 Augmented.

## 8. Evaluation Protocol

- Classification metrics are computed on the held-out **testing split of 995 images**.
- Accuracy is the proportion of correctly classified images.
- Precision, recall, and F1-score are macro-averaged across the three classes.
- Confusion matrices use rows as the actual class and columns as the predicted class.
- OOD calibration uses the training split for centroids and the validation split for the 95th-percentile feature-distance thresholds. The test split and `external_test` images are not used to fit the OOD calibration.

The evaluation results are documented in [`model_evaluation.md`](model_evaluation.md).

## 9. Reproducibility Notes

- Notebooks resolve the GTSRB location from the `GTSRB_DATASET_ROOT` environment variable, falling back to the standard `kagglehub` cache path under the user's home directory.
- The backend uses `.keras` files from `notebooks/backend/models/` together with the per-model OOD calibration JSON files.
- The root `models/` directory is a local duplicate used by the training notebooks; it is ignored by Git to avoid storing the same binary files twice.
- No model weights, training data, or experiment outputs were regenerated for the documentation finalization.
