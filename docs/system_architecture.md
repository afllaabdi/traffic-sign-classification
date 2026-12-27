# System Architecture

SIGNIFY is a local full-stack application composed of a Next.js frontend, a FastAPI backend, a model registry, a Google MobileNetV2 ImageNet pre-filter, four selectable classification models, and a per-model Hybrid OOD detector.

## 1. High-Level Architecture

```mermaid
flowchart LR
    U[User Browser] --> F[Next.js Frontend]

    F -->|GET /api/health| A[FastAPI Backend]
    F -->|GET /api/models| A
    F -->|GET /api/dataset| A
    F -->|POST /api/predict| A

    A --> P[Google MobileNetV2 ImageNet Pre-Filter]
    P -->|PASSED or UNAVAILABLE| R[Model Registry]
    P -->|REJECTED| X[Early Return: UNKNOWN, OOD SKIPPED]
    R --> M[Selected Model + OOD Calibration]
    M --> C[Preprocessing: RGB, 96x96, LANCZOS, /255]
    C --> I[Model Inference]
    I --> O[Hybrid OOD Detection]
    O --> A
    A --> F
```

The frontend also contains static evaluation data used by the **Model Analytics** page. Runtime predictions come from the FastAPI backend.

## 2. Frontend

- Framework: Next.js 14.2.15 App Router, React 18, TypeScript 5.
- Styling: Tailwind CSS 3.4.1.
- Icons: `lucide-react`; charts: `recharts`.
- API base URL: `NEXT_PUBLIC_API_URL` or `http://127.0.0.1:8000`.

Pages:

| Route | Page | Purpose |
|---|---|---|
| `/` | Overview | Project summary, dataset summary, model ranking, and workflow overview |
| `/recognition-studio` | Recognition Studio | Upload an image, choose a model, and inspect prediction, ImageNet filter, and OOD diagnostics |
| `/model-analytics` | Model Analytics | Compare four experiments using metrics, training curves, and confusion matrices |
| `/dataset-explorer` | Dataset Explorer | Show dataset size, split distribution, class balance, and preprocessing steps |

Important frontend modules:

- `notebooks/frontend/src/lib/api.ts` — API base URL, TypeScript response types, `fetchHealth`, `fetchModels`.
- `notebooks/frontend/src/hooks/use-backend-status.ts` — periodic `/api/health` polling.
- `notebooks/frontend/src/data/evaluation.ts` — static evaluation data and model metadata.
- `notebooks/frontend/src/components/recognition-studio.tsx` — upload, model selection, prediction, and diagnostics UI.
- `notebooks/frontend/src/components/model-analytics.tsx` — model comparison UI.
- `notebooks/frontend/src/components/dataset-explorer.tsx` — dataset explorer UI.

## 3. Backend

- Framework: FastAPI 0.115.6.
- Server: Uvicorn 0.34.0.
- Runtime: Python 3.10, TensorFlow 2.16.1, NumPy 1.26.4, Pillow 11.0.0.
- Entry point: `notebooks/backend/app/main.py`.

Backend modules:

| Module | Responsibility |
|---|---|
| `app/config.py` | Paths, classes, image size, thresholds, and environment variables |
| `app/model_registry.py` | Model specs, lazy model/detector loading, caching, and calibration path resolution |
| `app/ood.py` | Preprocessing, model loading, feature extraction, calibration loading, SHA256 validation, Hybrid OOD decision |
| `app/imagenet_filter.py` | Lazy Google MobileNetV2 ImageNet pre-filter and blacklist logic |
| `app/main.py` | FastAPI app, CORS, endpoints, request validation, response assembly |

The backend exposes CORS for local development origins on `localhost`, `127.0.0.1`, and `[::1]` across local ports.

## 4. Model Registry

`ModelRegistry` in `app/model_registry.py` defines four immutable `ModelSpec` entries:

| `model_id` | Name | Architecture | Scenario | Filename | Test Accuracy |
|---|---|---|---|---|---:|
| `custom_cnn_original` | Custom CNN Original | Custom CNN | Original | `custom_cnn_original.keras` | 99.90% |
| `custom_cnn_augmented` | Custom CNN Augmented | Custom CNN | Augmented | `custom_cnn_augmented.keras` | 99.80% |
| `mobilenetv2_original` | MobileNetV2 Original | MobileNetV2 | Original | `mobilenetv2_original.keras` | 97.29% |
| `mobilenetv2_augmented` | MobileNetV2 Augmented | MobileNetV2 | Augmented | `mobilenetv2_augmented.keras` | 97.39% |

Behavior:

- The default model is `custom_cnn_original`.
- Unknown `model_id` values return HTTP 400 with the valid choices.
- Models and OOD detectors are loaded lazily and cached per `model_id` under a lock.
- Switching models does not require restarting the backend.
- Each model has its own calibration file: `ood_calibration_<model_stem>.json`.
- The registry never falls back to another model's calibration file.

## 5. ImageNet Pre-Filter

Implementation: `app/imagenet_filter.py`.

Pipeline:

1. Convert the uploaded image to RGB.
2. Resize to `224 × 224` using bilinear resampling.
3. Apply MobileNetV2 `preprocess_input`.
4. Run Keras `MobileNetV2(weights="imagenet", include_top=True)`.
5. Decode the top-1 ImageNet prediction.
6. Reject only when:
   - the top-1 ImageNet class is in the 464-class blocked list, **and**
   - the total probability mass of blocked classes is at least `IMAGENET_FILTER_THRESHOLD` (default `0.60`).

Statuses:

- `PASSED`: continue to the selected classification model and Hybrid OOD.
- `REJECTED`: return `status="UNKNOWN"`, `model_executed=false`, and `ood_status="SKIPPED"`.
- `UNAVAILABLE`: continue with the selected model and Hybrid OOD; the filter failure is reported in `image_filter_reason`.

The ImageNet model is loaded lazily once and reused by a singleton.

## 6. Classification Models

### Custom CNN

- Input: `(96, 96, 3)`.
- Three convolution blocks: `Conv2D(32)`, `Conv2D(64)`, `Conv2D(128)`, each followed by BatchNormalization and MaxPooling2D.
- `Flatten` → `Dense(128, relu)` → `Dropout(0.5)` → `Dense(3, softmax)`.
- Parameter count: 2,453,955.
- Trained from scratch with Original and Augmented training data.

### MobileNetV2

- Input: `(96, 96, 3)`.
- Keras MobileNetV2 with ImageNet weights, `include_top=False`, alpha `1.0`, base frozen.
- Internal `Lambda(preprocess_input)(inputs * 255.0)`.
- `GlobalAveragePooling2D` → `Dense(128, relu)` → `Dropout(0.3)` → `Dense(3, softmax)`.
- Parameter count: 2,422,339.
- Trained with Original and Augmented training data.

Both model families use the same external preprocessing: RGB, `96 × 96` LANCZOS, and `/255.0`.

## 7. Hybrid OOD Detection

Implementation: `app/ood.py`.

For the selected model, the detector uses:

1. **Softmax confidence** compared with `confidence_threshold` (default 70%).
2. **Probability margin** between top-1 and top-2 compared with `margin_threshold` (default 10 percentage points).
3. **Feature-space distance** from the Global Max Pooling of the last 4D feature map to the predicted-class centroid, compared with a per-class threshold.

Calibration:

- Centroids are computed from the training split.
- Distance thresholds are the 95th percentile of validation-split distances for each class.
- Each calibration JSON stores `model_file`, `model_sha256`, `feature_layer`, `feature_pooling`, `feature_dim`, class order, centroids, thresholds, and calibration metadata.
- On load, the backend checks the model filename, SHA256 of the `.keras` file, and class list.

Per-model calibration:

| Model | Calibration File | Feature Layer | Feature Dimension | Distance Thresholds (SL30, SL50, Yield) |
|---|---|---|---:|---|
| Custom CNN Original | `ood_calibration_custom_cnn_original.json` | `max_pooling2d_11` | 128 | 51.04, 54.97, 38.58 |
| Custom CNN Augmented | `ood_calibration_custom_cnn_augmented.json` | `max_pooling2d_14` | 128 | 75.16, 97.99, 53.62 |
| MobileNetV2 Original | `ood_calibration_mobilenetv2_original.json` | `mobilenetv2_1.00_96` | 1280 | 1.78, 2.04, 1.69 |
| MobileNetV2 Augmented | `ood_calibration_mobilenetv2_augmented.json` | `mobilenetv2_1.00_96` | 1280 | 1.78, 2.04, 1.69 |

If the calibration file is missing, the endpoint returns HTTP 503 and `/api/models` marks `ood_calibration_available=false`. If the model file or calibration metadata does not match, the detector reports a clear error rather than silently using another model's calibration.

## 8. Request and Response Flow

### `GET /api/health`

Returns API status and the default model availability:

```json
{
  "status": "ok",
  "model_available": true,
  "model": "custom_cnn_original.keras",
  "ood_calibration_available": true,
  "ood_calibration": "ood_calibration_custom_cnn_original.json",
  "default_model_id": "custom_cnn_original",
  "available_models": [
    "custom_cnn_original",
    "custom_cnn_augmented",
    "mobilenetv2_original",
    "mobilenetv2_augmented"
  ]
}
```

### `GET /api/models`

Returns metadata for all four models, including `model_id`, `name`, `architecture`, `scenario`, `accuracy`, `filename`, `available`, `ood_calibration_available`, and `ood_calibration`.

### `GET /api/dataset`

Returns dataset summary:

```json
{
  "images": 6630,
  "classes": 3,
  "size": "96x96 RGB",
  "splits": {
    "training": 4641,
    "validation": 994,
    "testing": 995
  }
}
```

The response also includes per-class split counts.

### `POST /api/predict`

Request:

- `multipart/form-data`
- `file`: PNG, JPG, JPEG, or WEBP image, maximum 10 MB.
- `model_id`: optional form field; valid IDs listed above. Query parameter `?model_id=` is also supported.
- If omitted, `custom_cnn_original` is used.

Processing order:

```text
validate model_id and file
  -> ImageNet pre-filter
  -> if REJECTED: return UNKNOWN, model_executed=false, ood_status=SKIPPED
  -> load selected model + calibration
  -> preprocess image
  -> predict + Hybrid OOD
  -> return response
```

Important response fields:

| Field | Meaning |
|---|---|
| `success` | Request processed successfully |
| `prediction` | Predicted class or `Unknown / Tidak Dikenali` |
| `predicted_class` | Raw top-1 class before OOD override |
| `confidence` | Top-1 confidence in percent |
| `status` | `RECOGNIZED` or `UNKNOWN` |
| `probabilities` | Per-class probabilities in percent |
| `ood_status` | `PASSED`, `REJECTED`, or `SKIPPED` |
| `ood_analysis` | Confidence score, margin, feature distance, thresholds, feature layer, rejection reasons |
| `model_id`, `model_name`, `model_architecture`, `model_scenario`, `model_test_accuracy` | Selected model metadata |
| `model_executed` | `false` when the ImageNet pre-filter rejects before inference |
| `ood_calibration`, `ood_calibration_available` | Calibration artifact used |
| `image_filter_status`, `image_filter_label`, `image_filter_confidence`, `image_filter_reason` | ImageNet pre-filter diagnostics |
| `note` | Probabilistic-result disclaimer or rejection explanation |

Error statuses:

- `400`: invalid `model_id`, empty/oversized file, or invalid image.
- `415`: uploaded file is not an image content type.
- `503`: missing model/calibration, mismatched calibration, or runtime inference error.

## 9. Configuration

| Variable | Scope | Default | Purpose |
|---|---|---|---|
| `NEXT_PUBLIC_API_URL` | Frontend | `http://127.0.0.1:8000` | FastAPI base URL |
| `MODELS_DIR` | Backend | `notebooks/backend/models` | Directory containing `.keras` models and calibration JSON files |
| `OOD_CALIBRATION_DIR` | Backend | `MODELS_DIR` | Optional separate calibration directory |
| `IMAGENET_FILTER_THRESHOLD` | Backend | `0.60` | Minimum blocked-class probability mass for rejection |
| `UNKNOWN_THRESHOLD` | Backend | calibration value, fallback `70` | Optional confidence threshold override |
| `UNKNOWN_MARGIN_THRESHOLD` | Backend | calibration value, fallback `10` | Optional probability-margin override |
| `OOD_DISTANCE_SCALE` | Backend | `1.0` | Multiplier for calibrated distance thresholds |
| `MODEL_PATH` | Backend scripts | `MODELS_DIR/custom_cnn_original.keras` | Default single-model path for calibration/evaluation scripts |
| `GTSRB_DATASET_ROOT` | Notebooks | Kaggle cache path under the user home directory | GTSRB dataset location |

The backend does not load a `.env` file automatically; set environment variables in the shell before starting Uvicorn.
