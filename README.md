# SIGNIFY — Traffic Sign Intelligence

SIGNIFY is a machine-learning web application for classifying Indonesian traffic signs from three GTSRB classes: **Speed Limit 30 km/h**, **Speed Limit 50 km/h**, and **Yield**. It compares a Custom CNN trained from scratch with an ImageNet-pretrained MobileNetV2, supports Original and Augmented training scenarios, and serves all four saved models through a FastAPI backend and a Next.js dashboard.

The project combines a multi-model classification API, a Google MobileNetV2 ImageNet pre-filter, and a per-model Hybrid OOD detector. Models are selected at runtime without restarting the backend. No training is performed by the application.

**Documentation:** [Methodology](docs/methodology.md) · [Model Evaluation](docs/model_evaluation.md) · [System Architecture](docs/system_architecture.md) · [Screenshot Checklist](docs/screenshots/README.md)

---

## 1. Project Overview

- **Problem:** classify traffic-sign images into three selected GTSRB classes.
- **Approach:** compare a from-scratch Custom CNN and a frozen MobileNetV2 base, each trained on original and augmented data.
- **Serving:** FastAPI provides model selection, prediction, pre-filter, and OOD diagnostics; Next.js provides Recognition Studio, Model Analytics, and Dataset Explorer.
- **Safety layers:** a 464-class ImageNet blacklist pre-filter and a Hybrid OOD detector using confidence, probability margin, and feature-space distance.
- **Scope:** academic machine-learning project; all results are probabilistic and are not a substitute for production-grade traffic-sign recognition.

## 2. Key Features

- Four selectable models: `custom_cnn_original`, `custom_cnn_augmented`, `mobilenetv2_original`, and `mobilenetv2_augmented`.
- Lazy model loading and per-model caching; switching models does not require a backend restart.
- Google MobileNetV2 ImageNet pre-filter that rejects clearly non-sign objects before classification.
- Hybrid OOD detection with per-model calibration, SHA256 validation, and no cross-model calibration fallback.
- Per-model calibration and evaluation scripts.
- Interactive Recognition Studio with model cards, probabilities, filter diagnostics, and OOD diagnostics.
- Model Analytics page with actual metrics, training curves, and confusion matrices.
- Dataset Explorer with split distribution and class counts.
- Local development configuration with documented environment variables and Git LFS storage for `.keras` files.

## 3. Live Demo / Screenshots

No public deployment or live demo URL is currently available; the project runs locally. Screenshots are also **not included yet**. The required captures and workflow are listed in [docs/screenshots/README.md](docs/screenshots/README.md).

| # | Screenshot | Page / State | Status |
|---:|---|---|---|
| 1 | `01-overview.png` | `/` Overview dashboard | Not included |
| 2 | `02-recognition-result.png` | `/recognition-studio` known-sign result | Not included |
| 3 | `03-unknown-ood.png` | `/recognition-studio` unknown/OOD rejection | Not included |
| 4 | `04-model-analytics.png` | `/model-analytics` metrics and confusion matrix | Not included |
| 5 | `05-dataset-explorer.png` | `/dataset-explorer` dataset distribution | Not included |
| 6 | `06-api-docs.png` | FastAPI `/docs` | Not included |

## 4. Dataset

The project uses the **German Traffic Sign Recognition Benchmark (GTSRB)** from Kaggle:

```text
meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
```

Images are taken from the GTSRB `Train` directory for three classes and split by the project. Download is handled by [`download_dataset.ipynb`](download_dataset.ipynb).

| GTSRB Class ID | Class | Model Label | Total Images |
|---:|---|---|---:|
| 1 | Speed Limit 30 km/h | 0 | 2,220 |
| 2 | Speed Limit 50 km/h | 1 | 2,250 |
| 13 | Yield | 2 | 2,160 |
| | **Total** | | **6,630** |

Stratified split with `random_state=42`:

| Split | Total | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|---:|
| Training | 4,641 | 1,554 | 1,575 | 1,512 |
| Validation | 994 | 333 | 337 | 324 |
| Testing | 995 | 333 | 338 | 324 |

The preprocessing notebook verifies that the splits do not overlap and that all listed images exist. See [Methodology](docs/methodology.md) for details.

## 5. Data Preprocessing

All models use the same external preprocessing:

1. Open the image and convert it to RGB.
2. Resize to `96 × 96` pixels with `PIL.Image.Resampling.LANCZOS`.
3. Convert to a `float32` NumPy array.
4. Normalize with `image / 255.0` to the `[0, 1]` range.

The model input shape is `(96, 96, 3)`.

**MobileNetV2 note:** the saved MobileNetV2 models already include `Lambda(preprocess_input)(inputs * 255.0)` inside the model. The API therefore sends normalized `[0, 1]` images and does **not** apply `mobilenet_v2.preprocess_input` again, avoiding double preprocessing.

## 6. Data Augmentation

Training augmentations use `ImageDataGenerator` and are applied only to the training split:

| Parameter | Value |
|---|---:|
| `rotation_range` | 8 degrees |
| `width_shift_range` | 0.08 |
| `height_shift_range` | 0.08 |
| `zoom_range` | 0.10 |
| `fill_mode` | `nearest` |

Validation and testing images are not augmented. See [Methodology](docs/methodology.md) for the experimental scenarios.

## 7. Model Architectures

| Model | Architecture | Input | Scenario | Parameters |
|---|---|---|---|---:|
| Custom CNN Original | Custom CNN | `96 × 96 × 3` | Original | 2,453,955 |
| Custom CNN Augmented | Custom CNN | `96 × 96 × 3` | Augmented | 2,453,955 |
| MobileNetV2 Original | Keras MobileNetV2 ImageNet base | `96 × 96 × 3` | Original | 2,422,339 |
| MobileNetV2 Augmented | Keras MobileNetV2 ImageNet base | `96 × 96 × 3` | Augmented | 2,422,339 |

**Custom CNN:** three convolution blocks (`Conv2D(32)`, `Conv2D(64)`, `Conv2D(128)`) with BatchNormalization and MaxPooling2D, followed by Flatten, `Dense(128, relu)`, `Dropout(0.5)`, and `Dense(3, softmax)`. It is trained from scratch.

**MobileNetV2:** ImageNet weights with `include_top=False`, alpha `1.0`, and frozen convolutional base. The classification head is GlobalAveragePooling2D → `Dense(128, relu)` → `Dropout(0.3)` → `Dense(3, softmax)`. The internal preprocessing layer is part of the saved model.

## 8. Training Process

Training was performed in [`03_custom_cnn.ipynb`](notebooks/src/03_custom_cnn.ipynb) and [`04_mobilenetv2.ipynb`](notebooks/src/04_mobilenetv2.ipynb). The recorded configuration is:

| Setting | Custom CNN | MobileNetV2 |
|---|---|---|
| Optimizer | Adam, learning rate `0.001` | Adam, learning rate `0.001` |
| Loss | Sparse categorical cross-entropy | Sparse categorical cross-entropy |
| Batch size | 32 | 32 |
| Maximum epochs | 30 | 30 |
| Early stopping | `val_loss`, patience 7, restore best weights | Same |
| Learning-rate reduction | `val_loss`, factor 0.5, patience 3, min `1e-5` | Same |
| Checkpoint | Best `val_loss` | Best `val_loss` |

No training is executed by the running application. Saved `.keras` files are loaded by the backend.

## 9. Evaluation Results

Actual evaluation on the 995-image test split:

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Custom CNN Original | **99.90%** | 99.90% | 99.90% | 99.90% |
| Custom CNN Augmented | **99.80%** | 99.80% | 99.80% | 99.80% |
| MobileNetV2 Original | **97.29%** | 97.32% | 97.32% | 97.32% |
| MobileNetV2 Augmented | **97.39%** | 97.46% | 97.41% | 97.42% |

Precision, recall, and F1 are macro-averaged over the three classes. The source of truth for the application is [`results/model_evaluation.csv`](results/model_evaluation.csv); detailed discussion is in [Model Evaluation](docs/model_evaluation.md).

## 10. Confusion Matrices

Rows are actual classes; columns are predicted classes. Class order is Speed Limit 30, Speed Limit 50, Yield.

**Custom CNN Original**

| Actual \ Predicted | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 332 | 1 | 0 |
| Speed Limit 50 | 0 | 338 | 0 |
| Yield | 0 | 0 | 324 |

**Custom CNN Augmented**

| Actual \ Predicted | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 332 | 1 | 0 |
| Speed Limit 50 | 1 | 337 | 0 |
| Yield | 0 | 0 | 324 |

**MobileNetV2 Original**

| Actual \ Predicted | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 319 | 14 | 0 |
| Speed Limit 50 | 13 | 325 | 0 |
| Yield | 0 | 0 | 324 |

**MobileNetV2 Augmented**

| Actual \ Predicted | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 314 | 19 | 0 |
| Speed Limit 50 | 7 | 331 | 0 |
| Yield | 0 | 0 | 324 |

## 11. Analysis and Interpretation

- **Yield is classified perfectly by all four models** on the test split.
- **Errors occur between the two speed-limit classes**, which are visually similar at `96 × 96`.
- **Custom CNN Original** is the best model on this split: only one Speed Limit 30 image is predicted as Speed Limit 50.
- **Custom CNN Augmented** makes two errors and is 0.10 percentage points lower than Custom CNN Original.
- **MobileNetV2 Original** makes 27 errors; **MobileNetV2 Augmented** makes 26 errors, a 0.10 percentage-point improvement.
- MobileNetV2's lower result is consistent with a frozen ImageNet base and a small head on a three-class target dataset, while the Custom CNN is trained end-to-end.

## 12. System Architecture

```mermaid
flowchart LR
    U[User Browser] --> F[Next.js Frontend]
    F -->|GET /api/health| A[FastAPI Backend]
    F -->|GET /api/models| A
    F -->|GET /api/dataset| A
    F -->|POST /api/predict| A
    A --> P[Google MobileNetV2 ImageNet Pre-Filter]
    P -->|PASSED or UNAVAILABLE| R[Model Registry]
    P -->|REJECTED| X[UNKNOWN, OOD SKIPPED]
    R --> M[Selected Model + OOD Calibration]
    M --> C[Preprocess: RGB, 96x96, LANCZOS, /255]
    C --> I[Inference]
    I --> O[Hybrid OOD Detection]
    O --> A
    A --> F
```

The frontend serves the Overview, Recognition Studio, Model Analytics, and Dataset Explorer pages. Model Analytics uses static evaluation data from `notebooks/frontend/src/data/evaluation.ts`; predictions come from the FastAPI backend. Full component and endpoint details are in [System Architecture](docs/system_architecture.md).

## 13. ImageNet Pre-Filter

Implemented in `notebooks/backend/app/imagenet_filter.py`:

- Uses Keras MobileNetV2 with `weights="imagenet"`, `include_top=True`, loaded lazily once.
- Input: RGB, `224 × 224` bilinear resize, then MobileNetV2 `preprocess_input`.
- Has 464 blacklisted ImageNet class IDs covering foreign objects such as vehicles, animals, furniture, buildings, and household objects. Sign-related labels such as `street_sign`, `traffic_light`, and `parking_meter` are not blacklisted.
- **Rejects only when** the top-1 ImageNet class is blacklisted **and** the total blocked-class probability mass is `>= IMAGENET_FILTER_THRESHOLD` (default `0.60`).
- Status `PASSED`: continue to the selected model and Hybrid OOD.
- Status `REJECTED`: return `status="UNKNOWN"`, `model_executed=false`, `ood_status="SKIPPED"`; the classifier is not executed.
- Status `UNAVAILABLE`: if weights/cache are unavailable, continue with the selected model and report the filter failure.
- Limitations: ImageNet has no generic `tire`, `horse`, or `car` label; it maps to nearest labels such as `car_wheel`, `sorrel`, and vehicle classes. The filter is not a replacement for Hybrid OOD.

## 14. Hybrid OOD Detection

Implemented in `notebooks/backend/app/ood.py`. A prediction is accepted only when all three conditions hold:

1. **Softmax confidence** is at least the calibrated confidence threshold (default `70%`).
2. **Probability margin** between the top-1 and top-2 classes is at least the calibrated margin threshold (default `10` percentage points).
3. **Feature-space distance** from a global-max-pooled feature vector to the predicted-class centroid is at most that class's calibrated threshold.

Calibration uses training centroids and 95th-percentile validation feature distances. Each model has its own calibration artifact and feature layer:

| Model | Calibration File | Feature Layer | Dimension |
|---|---|---|---:|
| Custom CNN Original | `ood_calibration_custom_cnn_original.json` | `max_pooling2d_11` | 128 |
| Custom CNN Augmented | `ood_calibration_custom_cnn_augmented.json` | `max_pooling2d_14` | 128 |
| MobileNetV2 Original | `ood_calibration_mobilenetv2_original.json` | `mobilenetv2_1.00_96` | 1280 |
| MobileNetV2 Augmented | `ood_calibration_mobilenetv2_augmented.json` | `mobilenetv2_1.00_96` | 1280 |

The backend validates model filename, model SHA256, and class order. It never falls back to another model's calibration. Missing calibration returns HTTP 503. OOD evaluation summaries are available in [Model Evaluation](docs/model_evaluation.md).

## 15. Tech Stack

| Layer | Technology |
|---|---|
| Machine learning | TensorFlow/Keras 2.16.1, NumPy 1.26.4, Pillow 11.0.0, scikit-learn |
| Backend | Python 3.10.11, FastAPI 0.115.6, Uvicorn 0.34.0, python-multipart 0.0.20 |
| Frontend | Next.js 14.2.15, React 18, TypeScript 5, Tailwind CSS 3.4.1, lucide-react, recharts |
| Experiment tooling | Jupyter Notebook, kagglehub, Matplotlib, Seaborn |
| Storage | Git LFS for `.keras` model files; dataset and local manifests ignored by Git |

## 16. Project Structure

```text
.
├── README.md
├── requirements.txt                 # legacy notebook/experiment freeze; not for backend
├── .gitignore
├── .gitattributes                   # Git LFS rules for .keras files
├── download_dataset.ipynb
├── docs/
│   ├── methodology.md
│   ├── model_evaluation.md
│   ├── system_architecture.md
│   └── screenshots/
│       └── README.md                # capture checklist; no screenshots yet
├── external_test/
│   ├── known/
│   └── unknown/
├── notebooks/
│   ├── backend/
│   │   ├── app/
│   │   │   ├── config.py
│   │   │   ├── imagenet_filter.py
│   │   │   ├── main.py
│   │   │   ├── model_registry.py
│   │   │   └── ood.py
│   │   ├── models/                  # canonical .keras + calibration JSON files
│   │   ├── scripts/
│   │   │   ├── calibrate_ood.py
│   │   │   └── evaluate_ood.py
│   │   └── requirements.txt
│   ├── frontend/
│   │   ├── src/
│   │   ├── package.json
│   │   └── .env.local.example
│   └── src/
│       ├── 01_data_exploration.ipynb
│       ├── 02_data_preprocessing.ipynb
│       ├── 03_custom_cnn.ipynb
│       ├── 04_mobilenetv2.ipynb
│       ├── 05_model_evaluation.ipynb
│       └── 06_external_testing.ipynb
├── results/
│   ├── model_evaluation.csv
│   ├── ood_evaluation.json
│   ├── ood_evaluation_custom_cnn_augmented.json
│   ├── ood_external_predictions.csv
│   └── ood_external_predictions_custom_cnn_augmented.csv
├── dataset/                         # local only, ignored by Git
└── models/                          # local duplicate for notebooks, ignored by Git
```

`notebooks/backend/models/` is the canonical runtime location. The root `models/` duplicate is kept locally for notebook workflows and is not committed.

## 17. Installation Guide

### Prerequisites

- Git and Git LFS
- Python 3.10 (verified with 3.10.11)
- Node.js 20 and npm (verified with Node `v20.20.1`, npm `10.8.2`)

### Clone and Retrieve Models

```powershell
git clone https://github.com/afllaabdi/traffic-sign-classification.git
cd traffic-sign-classification
git lfs install
git lfs pull
```

### Backend

```powershell
cd notebooks/backend
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API documentation: <http://127.0.0.1:8000/docs>

### Frontend

Open a second terminal:

```powershell
cd notebooks/frontend
npm install
Copy-Item .env.local.example .env.local
npm run dev
```

Open <http://localhost:3000>.

### Dataset and Notebooks (Optional)

The dataset is not stored in Git. For notebook reproduction:

```powershell
$env:GTSRB_DATASET_ROOT = "path\to\gtsrb"
jupyter notebook
```

Run [`01_data_exploration.ipynb`](notebooks/src/01_data_exploration.ipynb), [`02_data_preprocessing.ipynb`](notebooks/src/02_data_preprocessing.ipynb), and the training notebooks in order. Use a separate environment if needed; the root `requirements.txt` is a historical full freeze and should not be installed into the backend environment. If a notebook expects models in the root `models/` directory, copy them from `notebooks/backend/models/` or point the notebook path to the canonical directory.

## 18. Environment Variables

| Variable | Scope | Default | Purpose |
|---|---|---|---|
| `NEXT_PUBLIC_API_URL` | Frontend | `http://127.0.0.1:8000` | Backend base URL |
| `MODELS_DIR` | Backend | `notebooks/backend/models` | Directory for `.keras` and calibration files |
| `OOD_CALIBRATION_DIR` | Backend | `MODELS_DIR` | Optional separate calibration directory |
| `IMAGENET_FILTER_THRESHOLD` | Backend | `0.60` | Minimum blocked-class probability mass |
| `UNKNOWN_THRESHOLD` | Backend | calibration value; fallback `70` | Optional confidence threshold override |
| `UNKNOWN_MARGIN_THRESHOLD` | Backend | calibration value; fallback `10` | Optional probability margin override |
| `OOD_DISTANCE_SCALE` | Backend | `1.0` | Multiplier for calibrated distance thresholds |
| `MODEL_PATH` | Backend scripts | `MODELS_DIR/custom_cnn_original.keras` | Default model path for calibration/evaluation scripts |
| `GTSRB_DATASET_ROOT` | Notebooks | Kaggle cache under the user home directory | GTSRB dataset location |

Backend does not load a `.env` file automatically; set values in the shell before starting Uvicorn. Frontend reads `.env.local`.

## 19. API Documentation

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | API status, default model, available model IDs, calibration status |
| `GET` | `/api/models` | Metadata and availability for all four models |
| `GET` | `/api/dataset` | Dataset totals, split sizes, and class counts |
| `POST` | `/api/predict` | Upload an image and run filter, selected model, and Hybrid OOD |

`POST /api/predict` accepts `multipart/form-data` with `file` (PNG/JPG/JPEG/WEBP, max 10 MB) and optional `model_id` as a form field or query parameter. Default: `custom_cnn_original`. Invalid model IDs return HTTP 400. Missing/mismatched models or calibrations return HTTP 503.

Key response fields: `success`, `prediction`, `predicted_class`, `confidence`, `status`, `probabilities`, `ood_status`, `ood_analysis`, `model_id`, `model_name`, `model_architecture`, `model_scenario`, `model_test_accuracy`, `model_executed`, `ood_calibration`, `ood_calibration_available`, `image_filter_status`, `image_filter_label`, `image_filter_confidence`, `image_filter_reason`, and `note`.

Full request/response details and processing order are in [System Architecture](docs/system_architecture.md).

## 20. Model and Dataset Storage Strategy

- **Canonical model location:** `notebooks/backend/models/`.
- **Git LFS:** `.keras` model files are tracked through Git LFS using `.gitattributes`. Calibration JSON files are small and tracked normally.
- **Root `models/`:** local duplicate for notebooks; ignored to avoid storing the binaries twice.
- **Dataset:** `dataset/` is ignored. The processed CSV manifests contain local paths and must be regenerated after downloading GTSRB.
- **No model changes for documentation:** no weights, training data, or evaluation artifacts were regenerated during documentation finalization; the four model files and calibration files remain the saved experiment outputs.
- **Integrity:** calibration files store the model SHA256. The current model checksums are:

| Model File | Size (bytes) | SHA256 |
|---|---:|---|
| `custom_cnn_original.keras` | 29,508,992 | `193c46b7fb170df91bdf4714ab3c6264ad164d0118bac9a22d647c548f02eb33` |
| `custom_cnn_augmented.keras` | 29,508,995 | `29e61f9b47183c693fa1633e923189133bddfc42a4bc520f654c3a42ffde8290` |
| `mobilenetv2_original.keras` | 11,600,260 | `21f77557af31a96be98246e385c7bf03caad96051ef9fd8e503aa7b0c67517ca` |
| `mobilenetv2_augmented.keras` | 11,600,300 | `a6501d13a4c5e32355f7752d4ef405cdfaf947310a5478d03f39fcdd0052cce0` |

## 21. Limitations and Notes

- Evaluation uses one stratified hold-out split, not k-fold cross-validation or repeated seeds.
- The model scope is limited to three GTSRB classes; it is not a general 43-class traffic-sign classifier.
- The external test set contains only six images (four known, two unknown), so external results are illustrative.
- OOD calibration is available for all four models, but dedicated evaluation JSON files currently exist only for the two Custom CNN models.
- `notebooks/src/05_model_evaluation.ipynb` and `results/01_data_exploration.html` still contain legacy metric values (`99.60%`, `100.00%`, `97.59%`, `97.39%`) and older confusion matrices. They are preserved as historical artifacts and are not used by the runtime. Use the actual metrics in this README, `results/model_evaluation.csv`, or [Model Evaluation](docs/model_evaluation.md).
- `httpx` is not installed in the backend environment, so `fastapi.testclient.TestClient` is unavailable; use Uvicorn with HTTP requests for endpoint checks.
- The root `requirements.txt` is a legacy notebook/experiment freeze (including a different TensorFlow/NumPy stack) and is not the backend dependency file.
- No screenshot assets are present yet.
- Predictions, filter results, OOD decisions, and calibration are probabilistic and do not guarantee perfect detection.

## 22. Future Improvements

- Publish the frontend and backend to a hosted demo and add live screenshots.
- Expand the model to additional traffic-sign classes and an Indonesian sign dataset.
- Add k-fold or repeated-seed evaluation and confidence intervals.
- Add a larger curated external and OOD benchmark for MobileNetV2 and Custom CNN models.
- Add automated API and frontend tests to CI.
- Explore lightweight fine-tuning of MobileNetV2 for the target domain.
- Add model-card metadata, monitoring, and explicit confidence calibration reporting.
- Replace legacy evaluation notebook/HTML outputs with a generated report tied to the current CSV.
- Add a project license before redistribution.

## 23. Credits and References

- **GTSRB:** J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, "Man and machine: Benchmarking driver assistance systems," *Neural Networks*, 2012; GTSRB dataset documentation.
- **Kaggle dataset:** `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign`.
- **Frameworks:** TensorFlow/Keras, FastAPI, Next.js, React, Tailwind CSS, scikit-learn, Pillow.
- **Model backbone:** MobileNetV2 (Sandler et al., 2018) as provided by Keras Applications with ImageNet weights.
- **Project:** SIGNIFY academic machine-learning project.

## 24. License

No license file is currently included in this repository. The project is an academic work; contact the repository owner before reusing or redistributing code, models, or dataset-derived artifacts. Add an explicit license file if the project is to be published as open source.
