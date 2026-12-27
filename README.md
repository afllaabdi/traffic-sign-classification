# SIGNIFY — Kecerdasan Rambu Lalu Lintas

SIGNIFY adalah aplikasi web machine learning untuk mengklasifikasikan rambu lalu lintas Indonesia dari tiga kelas GTSRB: **Speed Limit 30 km/h**, **Speed Limit 50 km/h**, dan **Yield**. Aplikasi ini membandingkan Custom CNN yang dilatih dari awal dengan MobileNetV2 yang telah dipretrain pada ImageNet, mendukung skenario pelatihan Original dan Augmented, serta menyajikan keempat model yang tersimpan melalui backend FastAPI dan dashboard Next.js.

Proyek ini menggabungkan API klasifikasi multi-model, pre-filter ImageNet Google MobileNetV2, dan detektor Hybrid OOD per model. Model dipilih saat runtime tanpa perlu me-restart backend. Aplikasi tidak melakukan pelatihan.

**Dokumentasi:** [Metodologi](docs/methodology.md) · [Evaluasi Model](docs/model_evaluation.md) · [Arsitektur Sistem](docs/system_architecture.md) · [Daftar Periksa Tangkapan Layar](docs/screenshots/README.md)

---

## 1. Ringkasan Proyek

- **Masalah:** mengklasifikasikan gambar rambu lalu lintas ke dalam tiga kelas GTSRB yang dipilih.
- **Pendekatan:** membandingkan Custom CNN dari awal dan basis MobileNetV2 yang dibekukan, masing-masing dilatih dengan data original dan augmented.
- **Penyajian:** FastAPI menyediakan pemilihan model, prediksi, pre-filter, dan diagnostik OOD; Next.js menyediakan Recognition Studio, Model Analytics, dan Dataset Explorer.
- **Lapisan pengaman:** pre-filter blacklist ImageNet 464 kelas dan detektor Hybrid OOD yang menggunakan confidence, probability margin, dan feature-space distance.
- **Cakupan:** proyek machine learning akademik; semua hasil bersifat probabilistik dan bukan pengganti pengenalan rambu lalu lintas tingkat produksi.

## 2. Fitur Utama

- Empat model yang dapat dipilih: `custom_cnn_original`, `custom_cnn_augmented`, `mobilenetv2_original`, dan `mobilenetv2_augmented`.
- Pemuatan model secara lazy dan caching per model; pergantian model tidak memerlukan restart backend.
- Pre-filter ImageNet Google MobileNetV2 yang menolak objek yang jelas bukan rambu sebelum klasifikasi.
- Deteksi Hybrid OOD dengan kalibrasi per model, validasi SHA256, dan tanpa fallback ke kalibrasi model lain.
- Skrip kalibrasi dan evaluasi per model.
- Recognition Studio interaktif dengan kartu model, probabilitas, diagnostik filter, dan diagnostik OOD.
- Halaman Model Analytics dengan metrik aktual, kurva pelatihan, dan confusion matrix.
- Dataset Explorer dengan distribusi split dan jumlah kelas.
- Konfigurasi pengembangan lokal dengan variabel environment yang terdokumentasi dan penyimpanan Git LFS untuk file `.keras`.

## 3. Demo Langsung / Tangkapan Layar

Belum tersedia deployment publik atau URL demo langsung; proyek dijalankan secara lokal. Tangkapan layar juga **belum disertakan**. Tangkapan yang diperlukan dan alur kerjanya tercantum di [docs/screenshots/README.md](docs/screenshots/README.md).

| # | Tangkapan Layar | Halaman / Status | Status |
|---:|---|---|---|
| 1 | `01-overview.png` | Dashboard `/` Overview | Belum disertakan |
| 2 | `02-recognition-result.png` | Hasil rambu yang dikenal di `/recognition-studio` | Belum disertakan |
| 3 | `03-unknown-ood.png` | Penolakan unknown/OOD di `/recognition-studio` | Belum disertakan |
| 4 | `04-model-analytics.png` | Metrik dan confusion matrix di `/model-analytics` | Belum disertakan |
| 5 | `05-dataset-explorer.png` | Distribusi dataset di `/dataset-explorer` | Belum disertakan |
| 6 | `06-api-docs.png` | `/docs` FastAPI | Belum disertakan |

## 4. Dataset

Proyek menggunakan **German Traffic Sign Recognition Benchmark (GTSRB)** dari Kaggle:

```text
meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
```

Gambar diambil dari direktori `Train` GTSRB untuk tiga kelas dan dibagi oleh proyek. Pengunduhan ditangani oleh [`download_dataset.ipynb`](download_dataset.ipynb).

| ID Kelas GTSRB | Kelas | Label Model | Total Gambar |
|---:|---|---|---:|
| 1 | Speed Limit 30 km/h | 0 | 2,220 |
| 2 | Speed Limit 50 km/h | 1 | 2,250 |
| 13 | Yield | 2 | 2,160 |
| | **Total** | | **6,630** |

Split terstratifikasi dengan `random_state=42`:

| Split | Total | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|---:|
| Training | 4,641 | 1,554 | 1,575 | 1,512 |
| Validation | 994 | 333 | 337 | 324 |
| Testing | 995 | 333 | 338 | 324 |

Notebook preprocessing memverifikasi bahwa split tidak tumpang tindih dan semua gambar yang tercantum ada. Lihat [Metodologi](docs/methodology.md) untuk detailnya.

## 5. Preprocessing Data

Semua model menggunakan preprocessing eksternal yang sama:

1. Buka gambar dan konversi ke RGB.
2. Resize ke `96 × 96` piksel dengan `PIL.Image.Resampling.LANCZOS`.
3. Konversi ke array NumPy `float32`.
4. Normalisasi dengan `image / 255.0` ke rentang `[0, 1]`.

Bentuk input model adalah `(96, 96, 3)`.

**Catatan MobileNetV2:** model MobileNetV2 yang tersimpan sudah menyertakan `Lambda(preprocess_input)(inputs * 255.0)` di dalam model. Karena itu, API mengirim gambar yang sudah dinormalisasi `[0, 1]` dan **tidak** menerapkan `mobilenet_v2.preprocess_input` lagi, sehingga mencegah preprocessing ganda.

## 6. Augmentasi Data

Augmentasi pelatihan menggunakan `ImageDataGenerator` dan hanya diterapkan pada split pelatihan:

| Parameter | Nilai |
|---|---:|
| `rotation_range` | 8 derajat |
| `width_shift_range` | 0.08 |
| `height_shift_range` | 0.08 |
| `zoom_range` | 0.10 |
| `fill_mode` | `nearest` |

Gambar validasi dan pengujian tidak diaugmentasi. Lihat [Metodologi](docs/methodology.md) untuk skenario eksperimen.

## 7. Arsitektur Model

| Model | Arsitektur | Input | Skenario | Parameter |
|---|---|---|---|---:|
| Custom CNN Original | Custom CNN | `96 × 96 × 3` | Original | 2,453,955 |
| Custom CNN Augmented | Custom CNN | `96 × 96 × 3` | Augmented | 2,453,955 |
| MobileNetV2 Original | Basis Keras MobileNetV2 ImageNet | `96 × 96 × 3` | Original | 2,422,339 |
| MobileNetV2 Augmented | Basis Keras MobileNetV2 ImageNet | `96 × 96 × 3` | Augmented | 2,422,339 |

**Custom CNN:** tiga blok konvolusi (`Conv2D(32)`, `Conv2D(64)`, `Conv2D(128)`) dengan BatchNormalization dan MaxPooling2D, diikuti Flatten, `Dense(128, relu)`, `Dropout(0.5)`, dan `Dense(3, softmax)`. Model ini dilatih dari awal.

**MobileNetV2:** bobot ImageNet dengan `include_top=False`, alpha `1.0`, dan basis konvolusi yang dibekukan. Head klasifikasi terdiri dari GlobalAveragePooling2D → `Dense(128, relu)` → `Dropout(0.3)` → `Dense(3, softmax)`. Layer preprocessing internal merupakan bagian dari model yang tersimpan.

## 8. Proses Pelatihan

Pelatihan dilakukan di [`03_custom_cnn.ipynb`](notebooks/src/03_custom_cnn.ipynb) dan [`04_mobilenetv2.ipynb`](notebooks/src/04_mobilenetv2.ipynb). Konfigurasi yang tercatat adalah:

| Pengaturan | Custom CNN | MobileNetV2 |
|---|---|---|
| Optimizer | Adam, learning rate `0.001` | Adam, learning rate `0.001` |
| Loss | Sparse categorical cross-entropy | Sparse categorical cross-entropy |
| Batch size | 32 | 32 |
| Maksimum epoch | 30 | 30 |
| Early stopping | `val_loss`, patience 7, restore best weights | Sama |
| Pengurangan learning rate | `val_loss`, factor 0.5, patience 3, min `1e-5` | Sama |
| Checkpoint | `val_loss` terbaik | `val_loss` terbaik |

Aplikasi yang berjalan tidak menjalankan pelatihan. File `.keras` yang tersimpan dimuat oleh backend.

## 9. Hasil Evaluasi

Evaluasi aktual pada split test 995 gambar:

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Custom CNN Original | **99.90%** | 99.90% | 99.90% | 99.90% |
| Custom CNN Augmented | **99.80%** | 99.80% | 99.80% | 99.80% |
| MobileNetV2 Original | **97.29%** | 97.32% | 97.32% | 97.32% |
| MobileNetV2 Augmented | **97.39%** | 97.46% | 97.41% | 97.42% |

Precision, recall, dan F1 dirata-ratakan secara makro untuk ketiga kelas. Sumber kebenaran untuk aplikasi adalah [`results/model_evaluation.csv`](results/model_evaluation.csv); pembahasan detail ada di [Evaluasi Model](docs/model_evaluation.md).

## 10. Confusion Matrix

Baris adalah kelas aktual; kolom adalah kelas prediksi. Urutan kelas adalah Speed Limit 30, Speed Limit 50, Yield.

**Custom CNN Original**

| Aktual \ Prediksi | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 332 | 1 | 0 |
| Speed Limit 50 | 0 | 338 | 0 |
| Yield | 0 | 0 | 324 |

**Custom CNN Augmented**

| Aktual \ Prediksi | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 332 | 1 | 0 |
| Speed Limit 50 | 1 | 337 | 0 |
| Yield | 0 | 0 | 324 |

**MobileNetV2 Original**

| Aktual \ Prediksi | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 319 | 14 | 0 |
| Speed Limit 50 | 13 | 325 | 0 |
| Yield | 0 | 0 | 324 |

**MobileNetV2 Augmented**

| Aktual \ Prediksi | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 314 | 19 | 0 |
| Speed Limit 50 | 7 | 331 | 0 |
| Yield | 0 | 0 | 324 |

## 11. Analisis dan Interpretasi

- **Yield diklasifikasikan dengan sempurna oleh keempat model** pada split test.
- **Kesalahan terjadi antara kedua kelas batas kecepatan**, yang secara visual mirip pada `96 × 96`.
- **Custom CNN Original** adalah model terbaik pada split ini: hanya satu gambar Speed Limit 30 yang diprediksi sebagai Speed Limit 50.
- **Custom CNN Augmented** membuat dua kesalahan dan 0.10 poin persentase lebih rendah dibandingkan Custom CNN Original.
- **MobileNetV2 Original** membuat 27 kesalahan; **MobileNetV2 Augmented** membuat 26 kesalahan, peningkatan 0.10 poin persentase.
- Hasil MobileNetV2 yang lebih rendah konsisten dengan basis ImageNet yang dibekukan dan head kecil pada dataset target tiga kelas, sedangkan Custom CNN dilatih secara end-to-end.

## 12. Arsitektur Sistem

```mermaid
flowchart LR
    U[Browser Pengguna] --> F[Frontend Next.js]
    F -->|GET /api/health| A[Backend FastAPI]
    F -->|GET /api/models| A
    F -->|GET /api/dataset| A
    F -->|POST /api/predict| A
    A --> P[Pre-Filter ImageNet Google MobileNetV2]
    P -->|PASSED atau UNAVAILABLE| R[Registry Model]
    P -->|REJECTED| X[UNKNOWN, OOD SKIPPED]
    R --> M[Model Terpilih + Kalibrasi OOD]
    M --> C[Preprocessing: RGB, 96x96, LANCZOS, /255]
    C --> I[Inferensi]
    I --> O[Deteksi Hybrid OOD]
    O --> A
    A --> F
```

Frontend menyajikan halaman Overview, Recognition Studio, Model Analytics, dan Dataset Explorer. Model Analytics menggunakan data evaluasi statis dari `notebooks/frontend/src/data/evaluation.ts`; prediksi berasal dari backend FastAPI. Detail lengkap komponen dan endpoint ada di [Arsitektur Sistem](docs/system_architecture.md).

## 13. Pre-Filter ImageNet

Diimplementasikan di `notebooks/backend/app/imagenet_filter.py`:

- Menggunakan Keras MobileNetV2 dengan `weights="imagenet"`, `include_top=True`, dimuat secara lazy satu kali.
- Input: RGB, resize bilinear `224 × 224`, lalu `preprocess_input` MobileNetV2.
- Memiliki 464 ID kelas ImageNet dalam blacklist yang mencakup objek asing seperti kendaraan, hewan, furnitur, bangunan, dan barang rumah tangga. Label terkait rambu seperti `street_sign`, `traffic_light`, dan `parking_meter` tidak dimasukkan ke blacklist.
- **Menolak hanya jika** kelas ImageNet top-1 ada dalam blacklist **dan** total massa probabilitas kelas yang diblokir `>= IMAGENET_FILTER_THRESHOLD` (default `0.60`).
- Status `PASSED`: lanjut ke model yang dipilih dan Hybrid OOD.
- Status `REJECTED`: kembalikan `status="UNKNOWN"`, `model_executed=false`, `ood_status="SKIPPED"`; classifier tidak dijalankan.
- Status `UNAVAILABLE`: jika bobot/cache tidak tersedia, lanjut dengan model yang dipilih dan laporkan kegagalan filter.
- Keterbatasan: ImageNet tidak memiliki label generik `tire`, `horse`, atau `car`; objek dipetakan ke label terdekat seperti `car_wheel`, `sorrel`, dan kelas kendaraan. Filter ini bukan pengganti Hybrid OOD.

## 14. Deteksi Hybrid OOD

Diimplementasikan di `notebooks/backend/app/ood.py`. Prediksi diterima hanya jika ketiga kondisi berikut terpenuhi:

1. **Softmax confidence** setidaknya sama dengan threshold confidence yang telah dikalibrasi (default `70%`).
2. **Probability margin** antara kelas top-1 dan top-2 setidaknya sama dengan threshold margin yang telah dikalibrasi (default `10` poin persentase).
3. **Feature-space distance** dari vektor fitur global-max-pooled ke centroid kelas yang diprediksi paling besar sama dengan threshold terkalibrasi kelas tersebut.

Kalibrasi menggunakan centroid pelatihan dan jarak fitur validasi persentil ke-95. Setiap model memiliki artefak kalibrasi dan feature layer sendiri:

| Model | File Kalibrasi | Feature Layer | Dimensi |
|---|---|---|---:|
| Custom CNN Original | `ood_calibration_custom_cnn_original.json` | `max_pooling2d_11` | 128 |
| Custom CNN Augmented | `ood_calibration_custom_cnn_augmented.json` | `max_pooling2d_14` | 128 |
| MobileNetV2 Original | `ood_calibration_mobilenetv2_original.json` | `mobilenetv2_1.00_96` | 1280 |
| MobileNetV2 Augmented | `ood_calibration_mobilenetv2_augmented.json` | `mobilenetv2_1.00_96` | 1280 |

Backend memvalidasi nama file model, SHA256 model, dan urutan kelas. Backend tidak pernah menggunakan kalibrasi model lain sebagai fallback. Kalibrasi yang hilang mengembalikan HTTP 503. Ringkasan evaluasi OOD tersedia di [Evaluasi Model](docs/model_evaluation.md).

## 15. Tech Stack

| Lapisan | Teknologi |
|---|---|
| Machine learning | TensorFlow/Keras 2.16.1, NumPy 1.26.4, Pillow 11.0.0, scikit-learn |
| Backend | Python 3.10.11, FastAPI 0.115.6, Uvicorn 0.34.0, python-multipart 0.0.20 |
| Frontend | Next.js 14.2.15, React 18, TypeScript 5, Tailwind CSS 3.4.1, lucide-react, recharts |
| Tooling eksperimen | Jupyter Notebook, kagglehub, Matplotlib, Seaborn |
| Penyimpanan | Git LFS untuk file model `.keras`; dataset dan manifest lokal diabaikan oleh Git |

## 16. Struktur Proyek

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
│   ├── speed_limit_30/
│   ├── speed_limit_50/
│   ├── yield/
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

`notebooks/backend/models/` adalah lokasi runtime kanonik. Duplikat `models/` di root disimpan secara lokal untuk alur kerja notebook dan tidak di-commit.

## 17. Panduan Instalasi

### Prasyarat

- Git dan Git LFS
- Python 3.10 (diverifikasi dengan 3.10.11)
- Node.js 20 dan npm (diverifikasi dengan Node `v20.20.1`, npm `10.8.2`)

### Clone dan Ambil Model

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

Dokumentasi API: <http://127.0.0.1:8000/docs>

### Frontend

Buka terminal kedua:

```powershell
cd notebooks/frontend
npm install
Copy-Item .env.local.example .env.local
npm run dev
```

Buka <http://localhost:3000>.

### Dataset dan Notebook (Opsional)

Dataset tidak disimpan di Git. Untuk reproduksi notebook:

```powershell
$env:GTSRB_DATASET_ROOT = "path\to\gtsrb"
jupyter notebook
```

Jalankan [`01_data_exploration.ipynb`](notebooks/src/01_data_exploration.ipynb), [`02_data_preprocessing.ipynb`](notebooks/src/02_data_preprocessing.ipynb), dan notebook pelatihan secara berurutan. Gunakan environment terpisah jika diperlukan; `requirements.txt` root adalah full freeze historis dan tidak boleh diinstal ke environment backend. Jika notebook mengharapkan model di direktori `models/` root, salin dari `notebooks/backend/models/` atau arahkan path notebook ke direktori kanonik.

## 18. Variabel Environment

| Variabel | Cakupan | Default | Tujuan |
|---|---|---|---|
| `NEXT_PUBLIC_API_URL` | Frontend | `http://127.0.0.1:8000` | Base URL backend |
| `MODELS_DIR` | Backend | `notebooks/backend/models` | Direktori untuk file `.keras` dan kalibrasi |
| `OOD_CALIBRATION_DIR` | Backend | `MODELS_DIR` | Direktori kalibrasi terpisah yang opsional |
| `IMAGENET_FILTER_THRESHOLD` | Backend | `0.60` | Massa probabilitas minimum kelas yang diblokir |
| `UNKNOWN_THRESHOLD` | Backend | nilai kalibrasi; fallback `70` | Override threshold confidence yang opsional |
| `UNKNOWN_MARGIN_THRESHOLD` | Backend | nilai kalibrasi; fallback `10` | Override probability margin yang opsional |
| `OOD_DISTANCE_SCALE` | Backend | `1.0` | Pengali threshold jarak yang telah dikalibrasi |
| `MODEL_PATH` | Skrip backend | `MODELS_DIR/custom_cnn_original.keras` | Path model default untuk skrip kalibrasi/evaluasi |
| `GTSRB_DATASET_ROOT` | Notebook | cache Kaggle di direktori home pengguna | Lokasi dataset GTSRB |

Backend tidak memuat file `.env` secara otomatis; atur nilai di shell sebelum menjalankan Uvicorn. Frontend membaca `.env.local`.

## 19. Dokumentasi API

| Method | Endpoint | Tujuan |
|---|---|---|
| `GET` | `/api/health` | Status API, model default, ID model yang tersedia, status kalibrasi |
| `GET` | `/api/models` | Metadata dan ketersediaan keempat model |
| `GET` | `/api/dataset` | Total dataset, ukuran split, dan jumlah kelas |
| `POST` | `/api/predict` | Unggah gambar dan jalankan filter, model yang dipilih, serta Hybrid OOD |

`POST /api/predict` menerima `multipart/form-data` dengan `file` (PNG/JPG/JPEG/WEBP, maks 10 MB) dan `model_id` opsional sebagai field form atau parameter query. Default: `custom_cnn_original`. ID model yang tidak valid mengembalikan HTTP 400. Model atau kalibrasi yang hilang/tidak cocok mengembalikan HTTP 503.

Field respons penting: `success`, `prediction`, `predicted_class`, `confidence`, `status`, `probabilities`, `ood_status`, `ood_analysis`, `model_id`, `model_name`, `model_architecture`, `model_scenario`, `model_test_accuracy`, `model_executed`, `ood_calibration`, `ood_calibration_available`, `image_filter_status`, `image_filter_label`, `image_filter_confidence`, `image_filter_reason`, dan `note`.

Detail lengkap request/response dan urutan pemrosesan ada di [Arsitektur Sistem](docs/system_architecture.md).

## 20. Strategi Penyimpanan Model dan Dataset

- **Lokasi model kanonik:** `notebooks/backend/models/`.
- **Git LFS:** file model `.keras` dilacak melalui Git LFS menggunakan `.gitattributes`. File JSON kalibrasi berukuran kecil dan dilacak secara normal.
- **`models/` root:** duplikat lokal untuk notebook; diabaikan agar biner tidak disimpan dua kali.
- **Dataset:** `dataset/` diabaikan. Manifest CSV yang telah diproses berisi path lokal dan harus dibuat ulang setelah mengunduh GTSRB.
- **Tidak ada perubahan model untuk dokumentasi:** tidak ada bobot, data pelatihan, atau artefak evaluasi yang dibuat ulang selama finalisasi dokumentasi; keempat file model dan file kalibrasi tetap merupakan output eksperimen yang tersimpan.
- **Integritas:** file kalibrasi menyimpan SHA256 model. Checksum model saat ini adalah:

| File Model | Ukuran (byte) | SHA256 |
|---|---:|---|
| `custom_cnn_original.keras` | 29,508,992 | `193c46b7fb170df91bdf4714ab3c6264ad164d0118bac9a22d647c548f02eb33` |
| `custom_cnn_augmented.keras` | 29,508,995 | `29e61f9b47183c693fa1633e923189133bddfc42a4bc520f654c3a42ffde8290` |
| `mobilenetv2_original.keras` | 11,600,260 | `21f77557af31a96be98246e385c7bf03caad96051ef9fd8e503aa7b0c67517ca` |
| `mobilenetv2_augmented.keras` | 11,600,300 | `a6501d13a4c5e32355f7752d4ef405cdfaf947310a5478d03f39fcdd0052cce0` |

## 21. Keterbatasan dan Catatan

- Evaluasi menggunakan satu stratified split hold-out, bukan k-fold cross-validation atau seed berulang.
- Cakupan model terbatas pada tiga kelas GTSRB; ini bukan classifier rambu lalu lintas umum untuk 43 kelas.
- Data test eksternal hanya berisi enam gambar (empat dikenal, dua unknown), sehingga hasil eksternal bersifat ilustratif.
- Kalibrasi OOD tersedia untuk keempat model, tetapi file JSON evaluasi khusus saat ini hanya ada untuk kedua model Custom CNN.
- `notebooks/src/05_model_evaluation.ipynb` dan `results/01_data_exploration.html` masih berisi nilai metrik lama (`99.60%`, `100.00%`, `97.59%`, `97.39%`) dan confusion matrix lama. Keduanya dipertahankan sebagai artefak historis dan tidak digunakan oleh runtime. Gunakan metrik aktual di README ini, `results/model_evaluation.csv`, atau [Evaluasi Model](docs/model_evaluation.md).
- `httpx` tidak terinstal di environment backend, sehingga `fastapi.testclient.TestClient` tidak tersedia; gunakan Uvicorn dengan request HTTP untuk pengujian endpoint.
- `requirements.txt` root adalah legacy notebook/experiment freeze (termasuk stack TensorFlow/NumPy yang berbeda) dan bukan file dependensi backend.
- Belum ada aset tangkapan layar.
- Prediksi, hasil filter, keputusan OOD, dan kalibrasi bersifat probabilistik dan tidak menjamin deteksi sempurna.

## 22. Pengembangan Selanjutnya

- Publikasikan frontend dan backend ke demo yang dihosting dan tambahkan tangkapan layar langsung.
- Perluas model ke kelas rambu lalu lintas tambahan dan dataset rambu Indonesia.
- Tambahkan evaluasi k-fold atau seed berulang serta interval kepercayaan.
- Tambahkan benchmark eksternal dan OOD yang lebih besar dan terkurasi untuk model MobileNetV2 dan Custom CNN.
- Tambahkan pengujian API dan frontend otomatis ke CI.
- Jelajahi fine-tuning ringan MobileNetV2 untuk domain target.
- Tambahkan metadata model card, monitoring, dan pelaporan kalibrasi confidence yang eksplisit.
- Ganti output notebook/HTML evaluasi lama dengan laporan yang dihasilkan dari CSV saat ini.
- Tambahkan lisensi proyek sebelum redistribusi.

## 23. Kredit dan Referensi

- **GTSRB:** J. Stallkamp, M. Schlipsing, J. Salmen, dan C. Igel, "Man and machine: Benchmarking driver assistance systems," *Neural Networks*, 2012; dokumentasi dataset GTSRB.
- **Dataset Kaggle:** `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign`.
- **Framework:** TensorFlow/Keras, FastAPI, Next.js, React, Tailwind CSS, scikit-learn, Pillow.
- **Backbone model:** MobileNetV2 (Sandler et al., 2018) sebagaimana disediakan oleh Keras Applications dengan bobot ImageNet.
- **Proyek:** proyek machine learning akademik SIGNIFY.

## 24. Lisensi

Belum ada file lisensi yang disertakan di repositori ini. Proyek ini merupakan karya akademik; hubungi pemilik repositori sebelum menggunakan kembali atau mendistribusikan ulang kode, model, atau artefak turunan dataset. Tambahkan file lisensi yang eksplisit jika proyek akan dipublikasikan sebagai open source.
