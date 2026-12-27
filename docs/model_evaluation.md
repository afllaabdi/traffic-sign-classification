# Model Evaluation

This document summarizes the actual classification performance of the four saved SIGNIFY models. All classification metrics are computed on the held-out testing split of 995 images from the selected GTSRB classes.

## 1. Evaluated Models

| Experiment | Architecture | Scenario | Model File |
|---|---|---|---|
| E1 | Custom CNN | Original | `custom_cnn_original.keras` |
| E2 | Custom CNN | Augmented | `custom_cnn_augmented.keras` |
| E3 | MobileNetV2 | Original | `mobilenetv2_original.keras` |
| E4 | MobileNetV2 | Augmented | `mobilenetv2_augmented.keras` |

The models are loaded from `notebooks/backend/models/` by the backend model registry. No retraining is performed.

## 2. Metric Definitions

- **Accuracy**: correctly classified images divided by 995 test images.
- **Precision**: macro-averaged precision over the three classes.
- **Recall**: macro-averaged recall over the three classes.
- **F1-score**: macro-averaged harmonic mean of precision and recall.

Values are shown to two decimal places; the unrounded values are kept in `results/model_evaluation.csv` and the frontend evaluation data.

## 3. Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Custom CNN Original | 99.90% | 99.90% | 99.90% | 99.90% |
| Custom CNN Augmented | 99.80% | 99.80% | 99.80% | 99.80% |
| MobileNetV2 Original | 97.29% | 97.32% | 97.32% | 97.32% |
| MobileNetV2 Augmented | 97.39% | 97.46% | 97.41% | 97.42% |

Custom CNN Original has the highest test accuracy among the four experiments. The two Custom CNN models outperform both MobileNetV2 models on this three-class test split. Augmentation slightly reduced Custom CNN accuracy, while it slightly improved MobileNetV2 accuracy.

## 4. Confusion Matrices

Rows represent the actual class; columns represent the predicted class.

### Custom CNN Original

| Actual \ Predicted | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 332 | 1 | 0 |
| Speed Limit 50 | 0 | 338 | 0 |
| Yield | 0 | 0 | 324 |

### Custom CNN Augmented

| Actual \ Predicted | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 332 | 1 | 0 |
| Speed Limit 50 | 1 | 337 | 0 |
| Yield | 0 | 0 | 324 |

### MobileNetV2 Original

| Actual \ Predicted | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 319 | 14 | 0 |
| Speed Limit 50 | 13 | 325 | 0 |
| Yield | 0 | 0 | 324 |

### MobileNetV2 Augmented

| Actual \ Predicted | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 314 | 19 | 0 |
| Speed Limit 50 | 7 | 331 | 0 |
| Yield | 0 | 0 | 324 |

## 5. Interpretation

- **Yield is classified perfectly by all four models** on the test split: all 324 Yield images are correct.
- **Errors are concentrated between the two speed-limit classes.** Speed Limit 30 and Speed Limit 50 are visually similar, especially at the 96 × 96 input resolution.
- **Custom CNN Original** makes only one error: one Speed Limit 30 image is predicted as Speed Limit 50.
- **Custom CNN Augmented** makes two errors: one Speed Limit 30 → Speed Limit 50 and one Speed Limit 50 → Speed Limit 30. The augmented model therefore loses 0.10 percentage points of accuracy compared with the original Custom CNN on this split.
- **MobileNetV2 Original** makes 27 errors, almost evenly split between the two speed-limit classes.
- **MobileNetV2 Augmented** makes 26 errors and improves accuracy by about 0.10 percentage points over MobileNetV2 Original, but its errors are more asymmetric: 19 Speed Limit 30 images are predicted as Speed Limit 50, while 7 Speed Limit 50 images are predicted as Speed Limit 30.
- The lower MobileNetV2 performance is consistent with using a frozen ImageNet-pretrained base and a small classification head on a three-class, 96 × 96 traffic-sign dataset; the Custom CNN is trained end-to-end on the target domain.

## 6. OOD Evaluation Artifacts

Two OOD evaluation JSON files are available:

| Model | Internal Test Known | Known Recognized | Known Rejected | FRR | Accepted Known Accuracy | External Known Recognized | External Known Accuracy | External Unknown Rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN Original | 995 | 954 | 41 | 4.12% | 99.90% | 4/4 | 75.00% | 2/2 |
| Custom CNN Augmented | 995 | 957 | 38 | 3.82% | 99.90% | 4/4 | 100.00% | 1/2 |

Source files:

- `results/ood_evaluation.json` — Custom CNN Original.
- `results/ood_evaluation_custom_cnn_augmented.json` — Custom CNN Augmented.
- `results/ood_external_predictions.csv` and `results/ood_external_predictions_custom_cnn_augmented.csv` — per-image external predictions.

The external test set contains only six images (four known signs and two unknown objects), so its metrics are illustrative rather than statistically robust. OOD calibration files exist for both MobileNetV2 models, but no separate MobileNetV2 OOD evaluation JSON is present in the repository.

## 7. Artifact Reconciliation

The actual re-evaluation of the four saved `.keras` files on `dataset/processed/test.csv` produced:

```text
Custom CNN Original   : 99.899497%
Custom CNN Augmented  : 99.798995%
MobileNetV2 Original  : 97.286432%
MobileNetV2 Augmented : 97.386935%
```

These values also match the training-notebook outputs in `notebooks/src/03_custom_cnn.ipynb` and `notebooks/src/04_mobilenetv2.ipynb`.

Runtime sources are synchronized to these actual values:

- `results/model_evaluation.csv`
- `notebooks/backend/app/model_registry.py`
- `notebooks/frontend/src/data/evaluation.ts`
- `README.md`

Legacy artifacts that still contain older values (`99.60%`, `100.00%`, `97.59%`, `97.39%`) and older confusion matrices:

- `notebooks/src/05_model_evaluation.ipynb`
- `results/01_data_exploration.html`

Those legacy notebook/HTML artifacts were left unchanged to preserve the experiment history and are not used by the application runtime. Any future report should use the actual values in the table above.

## 8. Evaluation Limitations

- Evaluation uses one stratified hold-out split; no k-fold cross-validation or repeated-seed evaluation is available.
- The task covers only three of the 43 GTSRB classes.
- Internal test images come from the same GTSRB domain as the training data.
- The external test set is very small (six images), so external accuracy and unknown-detection rates should not be treated as generalizable benchmarks.
- The reported metrics are point estimates; no confidence intervals or statistical significance tests are included.
- OOD evaluation is available only for the two Custom CNN calibrations in the current results directory.
