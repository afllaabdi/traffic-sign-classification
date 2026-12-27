# Arsitektur Sistem

SIGNIFY adalah aplikasi full-stack lokal yang terdiri dari frontend Next.js, backend FastAPI, model registry, pre-filter ImageNet Google MobileNetV2, empat model klasifikasi yang dapat dipilih, dan detektor Hybrid OOD per model.

## 1. Arsitektur Tingkat Tinggi

```mermaid
flowchart LR
    U[Browser Pengguna] --> F[Frontend Next.js]

    F -->|GET /api/health| A[Backend FastAPI]
    F -->|GET /api/models| A
    F -->|GET /api/dataset| A
    F -->|POST /api/predict| A

    A --> P[Pre-Filter ImageNet Google MobileNetV2]
    P -->|PASSED atau UNAVAILABLE| R[Registry Model]
    P -->|REJECTED| X[Kembalian Awal: UNKNOWN, OOD SKIPPED]
    R --> M[Model Terpilih + Kalibrasi OOD]
    M --> C[Preprocessing: RGB, 96x96, LANCZOS, /255]
    C --> I[Inferensi Model]
    I --> O[Deteksi Hybrid OOD]
    O --> A
    A --> F
```

Frontend juga berisi data evaluasi statis yang digunakan oleh halaman **Model Analytics**. Prediksi saat runtime berasal dari backend FastAPI.

## 2. Frontend

- Framework: Next.js 14.2.15 App Router, React 18, TypeScript 5.
- Styling: Tailwind CSS 3.4.1.
- Ikon: `lucide-react`; grafik: `recharts`.
- Base URL API: `NEXT_PUBLIC_API_URL` atau `http://127.0.0.1:8000`.

Halaman:

| Route | Halaman | Tujuan |
|---|---|---|
| `/` | Overview | Ringkasan proyek, ringkasan dataset, peringkat model, dan ringkasan alur kerja |
| `/recognition-studio` | Recognition Studio | Unggah gambar, pilih model, dan periksa prediksi, filter ImageNet, serta diagnostik OOD |
| `/model-analytics` | Model Analytics | Bandingkan empat eksperimen menggunakan metrik, kurva pelatihan, dan confusion matrix |
| `/dataset-explorer` | Dataset Explorer | Tampilkan ukuran dataset, distribusi split, keseimbangan kelas, dan langkah preprocessing |

Modul frontend penting:

- `notebooks/frontend/src/lib/api.ts` — base URL API, tipe respons TypeScript, `fetchHealth`, `fetchModels`.
- `notebooks/frontend/src/hooks/use-backend-status.ts` — polling `/api/health` secara berkala.
- `notebooks/frontend/src/data/evaluation.ts` — data evaluasi statis dan metadata model.
- `notebooks/frontend/src/components/recognition-studio.tsx` — UI unggah, pemilihan model, prediksi, dan diagnostik.
- `notebooks/frontend/src/components/model-analytics.tsx` — UI perbandingan model.
- `notebooks/frontend/src/components/dataset-explorer.tsx` — UI dataset explorer.

## 3. Backend

- Framework: FastAPI 0.115.6.
- Server: Uvicorn 0.34.0.
- Runtime: Python 3.10, TensorFlow 2.16.1, NumPy 1.26.4, Pillow 11.0.0.
- Entry point: `notebooks/backend/app/main.py`.

Modul backend:

| Modul | Tanggung Jawab |
|---|---|
| `app/config.py` | Path, kelas, ukuran gambar, threshold, dan variabel environment |
| `app/model_registry.py` | Spesifikasi model, pemuatan model/detektor secara lazy, caching, dan resolusi path kalibrasi |
| `app/ood.py` | Preprocessing, pemuatan model, ekstraksi fitur, pemuatan kalibrasi, validasi SHA256, keputusan Hybrid OOD |
| `app/imagenet_filter.py` | Pre-filter ImageNet Google MobileNetV2 secara lazy dan logika blacklist |
| `app/main.py` | Aplikasi FastAPI, CORS, endpoint, validasi request, penyusunan respons |

Backend menyediakan CORS untuk origin pengembangan lokal pada `localhost`, `127.0.0.1`, dan `[::1]` di berbagai port lokal.

## 4. Model Registry

`ModelRegistry` di `app/model_registry.py` mendefinisikan empat entri `ModelSpec` immutable:

| `model_id` | Nama | Arsitektur | Skenario | Nama File | Accuracy Test |
|---|---|---|---|---|---:|
| `custom_cnn_original` | Custom CNN Original | Custom CNN | Original | `custom_cnn_original.keras` | 99.90% |
| `custom_cnn_augmented` | Custom CNN Augmented | Custom CNN | Augmented | `custom_cnn_augmented.keras` | 99.80% |
| `mobilenetv2_original` | MobileNetV2 Original | MobileNetV2 | Original | `mobilenetv2_original.keras` | 97.29% |
| `mobilenetv2_augmented` | MobileNetV2 Augmented | MobileNetV2 | Augmented | `mobilenetv2_augmented.keras` | 97.39% |

Perilaku:

- Model default adalah `custom_cnn_original`.
- Nilai `model_id` yang tidak dikenal mengembalikan HTTP 400 beserta pilihan yang valid.
- Model dan detektor OOD dimuat secara lazy dan di-cache per `model_id` di bawah lock.
- Pergantian model tidak memerlukan restart backend.
- Setiap model memiliki file kalibrasi sendiri: `ood_calibration_<model_stem>.json`.
- Registry tidak pernah menggunakan file kalibrasi milik model lain sebagai fallback.

## 5. Pre-Filter ImageNet

Implementasi: `app/imagenet_filter.py`.

Pipeline:

1. Konversi gambar yang diunggah ke RGB.
2. Resize ke `224 × 224` menggunakan bilinear resampling.
3. Terapkan `preprocess_input` MobileNetV2.
4. Jalankan Keras `MobileNetV2(weights="imagenet", include_top=True)`.
5. Dekode prediksi ImageNet top-1.
6. Tolak hanya jika:
   - kelas ImageNet top-1 ada dalam daftar blokir 464 kelas, **dan**
   - total massa probabilitas kelas yang diblokir setidaknya `IMAGENET_FILTER_THRESHOLD` (default `0.60`).

Status:

- `PASSED`: lanjut ke model klasifikasi yang dipilih dan Hybrid OOD.
- `REJECTED`: kembalikan `status="UNKNOWN"`, `model_executed=false`, dan `ood_status="SKIPPED"`.
- `UNAVAILABLE`: lanjut dengan model yang dipilih dan Hybrid OOD; kegagalan filter dilaporkan di `image_filter_reason`.

Model ImageNet dimuat secara lazy satu kali dan digunakan kembali melalui singleton.

## 6. Model Klasifikasi

### Custom CNN

- Input: `(96, 96, 3)`.
- Tiga blok konvolusi: `Conv2D(32)`, `Conv2D(64)`, `Conv2D(128)`, masing-masing diikuti BatchNormalization dan MaxPooling2D.
- `Flatten` → `Dense(128, relu)` → `Dropout(0.5)` → `Dense(3, softmax)`.
- Jumlah parameter: 2,453,955.
- Dilatih dari awal dengan data pelatihan Original dan Augmented.

### MobileNetV2

- Input: `(96, 96, 3)`.
- Keras MobileNetV2 dengan bobot ImageNet, `include_top=False`, alpha `1.0`, basis dibekukan.
- Internal `Lambda(preprocess_input)(inputs * 255.0)`.
- `GlobalAveragePooling2D` → `Dense(128, relu)` → `Dropout(0.3)` → `Dense(3, softmax)`.
- Jumlah parameter: 2,422,339.
- Dilatih dengan data pelatihan Original dan Augmented.

Kedua keluarga model menggunakan preprocessing eksternal yang sama: RGB, `96 × 96` LANCZOS, dan `/255.0`.

## 7. Deteksi Hybrid OOD

Implementasi: `app/ood.py`.

Untuk model yang dipilih, detektor menggunakan:

1. **Softmax confidence** dibandingkan dengan `confidence_threshold` (default 70%).
2. **Probability margin** antara top-1 dan top-2 dibandingkan dengan `margin_threshold` (default 10 poin persentase).
3. **Feature-space distance** dari Global Max Pooling pada feature map 4D terakhir ke centroid kelas yang diprediksi, dibandingkan dengan threshold per kelas.

Kalibrasi:

- Centroid dihitung dari split pelatihan.
- Threshold jarak adalah persentil ke-95 dari jarak split validasi untuk setiap kelas.
- Setiap JSON kalibrasi menyimpan `model_file`, `model_sha256`, `feature_layer`, `feature_pooling`, `feature_dim`, urutan kelas, centroid, threshold, dan metadata kalibrasi.
- Saat dimuat, backend memeriksa nama file model, SHA256 file `.keras`, dan daftar kelas.

Kalibrasi per model:

| Model | File Kalibrasi | Feature Layer | Dimensi Fitur | Threshold Jarak (SL30, SL50, Yield) |
|---|---|---|---:|---|
| Custom CNN Original | `ood_calibration_custom_cnn_original.json` | `max_pooling2d_11` | 128 | 51.04, 54.97, 38.58 |
| Custom CNN Augmented | `ood_calibration_custom_cnn_augmented.json` | `max_pooling2d_14` | 128 | 75.16, 97.99, 53.62 |
| MobileNetV2 Original | `ood_calibration_mobilenetv2_original.json` | `mobilenetv2_1.00_96` | 1280 | 1.78, 2.04, 1.69 |
| MobileNetV2 Augmented | `ood_calibration_mobilenetv2_augmented.json` | `mobilenetv2_1.00_96` | 1280 | 1.78, 2.04, 1.69 |

Jika file kalibrasi hilang, endpoint mengembalikan HTTP 503 dan `/api/models` menandai `ood_calibration_available=false`. Jika file model atau metadata kalibrasi tidak cocok, detektor melaporkan error yang jelas daripada diam-diam menggunakan kalibrasi model lain.

## 8. Alur Request dan Response

### `GET /api/health`

Mengembalikan status API dan ketersediaan model default:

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

Mengembalikan metadata untuk keempat model, termasuk `model_id`, `name`, `architecture`, `scenario`, `accuracy`, `filename`, `available`, `ood_calibration_available`, dan `ood_calibration`.

### `GET /api/dataset`

Mengembalikan ringkasan dataset:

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

Respons ini juga menyertakan jumlah per kelas untuk setiap split.

### `POST /api/predict`

Request:

- `multipart/form-data`
- `file`: gambar PNG, JPG, JPEG, atau WEBP, maksimum 10 MB.
- `model_id`: field form opsional; ID valid tercantum di atas. Parameter query `?model_id=` juga didukung.
- Jika tidak diberikan, `custom_cnn_original` digunakan.

Urutan pemrosesan:

```text
validate model_id and file
  -> ImageNet pre-filter
  -> if REJECTED: return UNKNOWN, model_executed=false, ood_status=SKIPPED
  -> load selected model + calibration
  -> preprocess image
  -> predict + Hybrid OOD
  -> return response
```

Field respons penting:

| Field | Makna |
|---|---|
| `success` | Request berhasil diproses |
| `prediction` | Kelas yang diprediksi atau `Unknown / Tidak Dikenali` |
| `predicted_class` | Kelas top-1 mentah sebelum override OOD |
| `confidence` | Confidence top-1 dalam persen |
| `status` | `RECOGNIZED` atau `UNKNOWN` |
| `probabilities` | Probabilitas per kelas dalam persen |
| `ood_status` | `PASSED`, `REJECTED`, atau `SKIPPED` |
| `ood_analysis` | Confidence score, margin, jarak fitur, threshold, feature layer, alasan penolakan |
| `model_id`, `model_name`, `model_architecture`, `model_scenario`, `model_test_accuracy` | Metadata model yang dipilih |
| `model_executed` | `false` saat pre-filter ImageNet menolak sebelum inferensi |
| `ood_calibration`, `ood_calibration_available` | Artefak kalibrasi yang digunakan |
| `image_filter_status`, `image_filter_label`, `image_filter_confidence`, `image_filter_reason` | Diagnostik pre-filter ImageNet |
| `note` | Peringatan hasil probabilistik atau penjelasan penolakan |

Status error:

- `400`: `model_id` tidak valid, file kosong/terlalu besar, atau gambar tidak valid.
- `415`: file yang diunggah bukan content type gambar.
- `503`: model/kalibrasi hilang, kalibrasi tidak cocok, atau error inferensi runtime.

## 9. Konfigurasi

| Variabel | Cakupan | Default | Tujuan |
|---|---|---|---|
| `NEXT_PUBLIC_API_URL` | Frontend | `http://127.0.0.1:8000` | Base URL FastAPI |
| `MODELS_DIR` | Backend | `notebooks/backend/models` | Direktori yang berisi model `.keras` dan file JSON kalibrasi |
| `OOD_CALIBRATION_DIR` | Backend | `MODELS_DIR` | Direktori kalibrasi terpisah yang opsional |
| `IMAGENET_FILTER_THRESHOLD` | Backend | `0.60` | Massa probabilitas minimum kelas yang diblokir untuk penolakan |
| `UNKNOWN_THRESHOLD` | Backend | nilai kalibrasi, fallback `70` | Override threshold confidence yang opsional |
| `UNKNOWN_MARGIN_THRESHOLD` | Backend | nilai kalibrasi, fallback `10` | Override probability margin yang opsional |
| `OOD_DISTANCE_SCALE` | Backend | `1.0` | Pengali threshold jarak yang telah dikalibrasi |
| `MODEL_PATH` | Skrip backend | `MODELS_DIR/custom_cnn_original.keras` | Path model tunggal default untuk skrip kalibrasi/evaluasi |
| `GTSRB_DATASET_ROOT` | Notebook | path cache Kaggle di direktori home pengguna | Lokasi dataset GTSRB |

Backend tidak memuat file `.env` secara otomatis; atur variabel environment di shell sebelum menjalankan Uvicorn.
