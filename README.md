# 🚦 SIGNIFY

### Klasifikasi Rambu Lalu Lintas Berbasis Deep Learning dengan Deteksi Tidak Dikenal / OOD

[![Live Demo](https://img.shields.io/badge/Live_Demo-signify.fla.my.id-blue?style=flat-square&logo=cloudflare&logoColor=white)](https://signify.fla.my.id)
[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16.1-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.6-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-14.2.15-black?logo=nextdotjs&logoColor=white)](https://nextjs.org/)

<div align="center">
  <img src="https://img.shields.io/badge/Best_Accuracy-99.90%25-brightgreen" alt="Akurasi Terbaik">
  <img src="https://img.shields.io/badge/Models-4-blue" alt="Model">
  <img src="https://img.shields.io/badge/Architectures-2-orange" alt="Arsitektur">
  <img src="https://img.shields.io/badge/Classes-3-purple" alt="Kelas">
</div>

<p align="center">
  <img src="docs/images/live-recognition-studio.png" alt="Antarmuka halaman Recognition Studio SIGNIFY" width="880">
  <br>
  <em>Halaman Recognition Studio pada aplikasi SIGNIFY yang dapat diakses di <a href="https://signify.fla.my.id">signify.fla.my.id</a>.</em>
</p>

---

## 📋 Daftar Isi

- [Ikhtisar](#-ikhtisar)
  - [Konteks Akademik](#konteks-akademik)
  - [Latar Belakang dan Tujuan Proyek](#latar-belakang-dan-tujuan-proyek)
  - [Model yang Dibandingkan](#model-yang-dibandingkan)
- [Dataset](#-dataset)
  - [Sumber dan Pemilihan Data](#sumber-dan-pemilihan-data)
  - [Distribusi Kelas](#distribusi-kelas)
  - [Pembagian Train, Validation, dan Test](#pembagian-train-validation-dan-test)
  - [Prapemrosesan](#prapemrosesan)
  - [Augmentasi Data](#augmentasi-data)
- [Arsitektur Model](#-arsitektur-model)
  - [1. Custom CNN (Dari Nol)](#1-custom-cnn-dari-nol)
  - [2. MobileNetV2 (Base ImageNet Dibekukan)](#2-mobilenetv2-base-imagenet-dibekukan)
  - [Konfigurasi Pelatihan](#konfigurasi-pelatihan)
- [Skenario Pelatihan](#-skenario-pelatihan)
  - [Matriks Eksperimen](#matriks-eksperimen)
  - [Original vs Augmented](#original-vs-augmented)
- [Perbandingan Performa](#-perbandingan-performa)
  - [Metrik Keseluruhan](#metrik-keseluruhan)
  - [Perbandingan Akurasi](#perbandingan-akurasi)
  - [Kurva Pelatihan](#kurva-pelatihan)
  - [Analisis Model Terbaik](#analisis-model-terbaik)
- [Evaluasi Mendetail](#-evaluasi-mendetail)
  - [Laporan Klasifikasi](#laporan-klasifikasi)
  - [Confusion Matrix](#confusion-matrix)
  - [Analisis per Kelas](#analisis-per-kelas)
  - [Catatan Evaluasi](#catatan-evaluasi)
- [Deteksi Tidak Dikenal (OOD)](#-deteksi-tidak-dikenal-ood)
  - [Perbedaan Deteksi OOD dengan Klasifikasi](#perbedaan-deteksi-ood-dengan-klasifikasi)
  - [Alur Deteksi](#alur-deteksi)
  - [Ambang Batas dan Kalibrasi](#ambang-batas-dan-kalibrasi)
  - [Contoh Diterima vs Ditolak](#contoh-diterima-vs-ditolak)
  - [Ringkasan Evaluasi OOD](#ringkasan-evaluasi-ood)
  - [Keterbatasan OOD](#keterbatasan-ood)
- [Fitur Utama](#-fitur-utama)
- [Instalasi](#-instalasi)
  - [Prasyarat](#prasyarat)
  - [Clone Repositori](#clone-repositori)
  - [Setup Backend](#setup-backend)
  - [Setup Frontend](#setup-frontend)
  - [Opsional: Notebook dan Dataset](#opsional-notebook-dan-dataset)
- [Penggunaan](#-penggunaan)
  - [Menjalankan Secara Lokal](#menjalankan-secara-lokal)
  - [Endpoint API](#endpoint-api)
  - [Contoh API](#contoh-api)
  - [Environment Variable](#environment-variable)
- [Demo Langsung](#-demo-langsung)
- [Struktur Proyek](#-struktur-proyek)
- [Teknologi yang Digunakan](#-teknologi-yang-digunakan)
- [Arsitektur Deployment](#-arsitektur-deployment)
- [Referensi](#-referensi)
- [Kontributor](#-kontributor)
- [Lisensi](#-lisensi)
- [Statistik Singkat](#-statistik-singkat)

---

## 🎯 Ikhtisar

**SIGNIFY** adalah aplikasi machine learning full-stack yang mengklasifikasikan gambar rambu lalu lintas ke dalam tiga kelas terpilih dari **German Traffic Sign Recognition Benchmark (GTSRB)**: **Batas Kecepatan 30 km/jam**, **Batas Kecepatan 50 km/jam**, dan **Yield (Beri Jalan)**. Proyek ini membandingkan Custom CNN yang dilatih dari nol dengan model transfer learning MobileNetV2, masing-masing dilatih menggunakan data original dan augmented, lalu melayani keempat model melalui backend FastAPI dan dashboard Next.js.

### Konteks Akademik

- **Mata Kuliah**: Machine Learning
- **Institusi**: Universitas Muhammadiyah Malang
- **Jenis Proyek**: Tugas Akhir (UAP)
- **Semester**: 7

### Latar Belakang dan Tujuan Proyek

Pengenalan rambu lalu lintas adalah tugas persepsi inti untuk sistem bantuan pengemudi. Classifier yang hanya dilatih pada beberapa kelas akan tetap mengeluarkan salah satu kelas tersebut untuk input apa pun, bahkan saat gambar merupakan rambu lain atau bukan rambu sama sekali. SIGNIFY mengatasi hal ini dengan:

- Pipeline dataset GTSRB tiga kelas yang reproducible dengan pembagian stratified.
- Perbandingan terkontrol antara **Custom CNN** dan **MobileNetV2** serta antara **Original** dan **Augmented**.
- Evaluasi lengkap pada test split berisi 995 gambar menggunakan accuracy, macro precision, macro recall, macro F1-score, confusion matrix, dan laporan klasifikasi per kelas.
- Lapisan **Deteksi Tidak Dikenal / Out-of-Distribution (OOD)** yang menggabungkan pre-filter ImageNet, softmax confidence, probability margin, dan feature-space distance.
- Dashboard web multi-model untuk klasifikasi satu gambar, perbandingan model, eksplorasi dataset, dan diagnostik prediksi.

Semua metrik yang dilaporkan dihitung dari model `.keras` yang tersimpan dan test split saat ini. Tidak ada model yang dilatih saat runtime.

### Model yang Dibandingkan

| Arsitektur | Strategi Pelatihan | Skenario |
|---|---|---|
| **Custom CNN** | Dilatih dari nol pada training split SIGNIFY | Original, Augmented |
| **MobileNetV2** | Feature extractor ImageNet pretrained yang dibekukan dengan classification head baru | Original, Augmented |

Kedua arsitektur dievaluasi pada test split non-augmented yang sama sehingga eksperimen Original dan Augmented dapat dibandingkan secara langsung.

---

## 📊 Dataset

### Sumber dan Pemilihan Data

- **Dataset**: German Traffic Sign Recognition Benchmark (GTSRB)
- **Sumber Kaggle**: `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign`
- **Notebook unduhan**: [`download_dataset.ipynb`](download_dataset.ipynb) menggunakan `kagglehub`
- **Jumlah kelas GTSRB asli**: 43 kelas (unduhan penuh Kaggle berisi 51,882 file gambar; `Train.csv` mendaftarkan 39,209 entri training dan `Test.csv` mendaftarkan 12,630 entri test)
- **Kelas terpilih**: 3 kelas dari folder `Train` GTSRB, dipilih di [`notebooks/src/02_data_preprocessing.ipynb`](notebooks/src/02_data_preprocessing.ipynb)
- **Gambar terpilih**: 6,630 gambar
- **Pemetaan kelas**: ID kelas GTSRB `1 → 0`, `2 → 1`, `13 → 2`
- **Ukuran input**: `96 × 96 × 3` RGB

<p align="center">
  <img src="docs/images/live-dataset-explorer.png" alt="Halaman Dataset Explorer SIGNIFY" width="880">
  <br>
  <em>Halaman Dataset Explorer menampilkan distribusi kelas, proporsi split, dan ringkasan pipeline prapemrosesan.</em>
</p>

### Distribusi Kelas

| ID GTSRB | Kelas | Label Model | Training | Validation | Testing | Total |
|---:|---|---|---:|---:|---:|---:|
| 1 | Batas Kecepatan 30 km/jam | 0 | 1,554 | 333 | 333 | 2,220 |
| 2 | Batas Kecepatan 50 km/jam | 1 | 1,575 | 337 | 338 | 2,250 |
| 13 | Yield | 2 | 1,512 | 324 | 324 | 2,160 |
| | **Total** | | **4,641** | **994** | **995** | **6,630** |

### Pembagian Train, Validation, dan Test

Dataset terpilih dibagi menggunakan `train_test_split` dari `scikit-learn` dengan stratifikasi dan `random_state=42`:

1. 70% untuk training dan 30% sebagai himpunan sementara.
2. Himpunan sementara dibagi menjadi dua bagian sama besar untuk validation dan testing (masing-masing 15%).

Notebook prapemrosesan memverifikasi bahwa tidak ada overlap antar-split dan setiap path gambar yang terdaftar benar-benar ada. Manifest hasil proses disimpan secara lokal di `dataset/processed/` sebagai `train.csv`, `validation.csv`, dan `test.csv`.

### Prapemrosesan

Keempat model berbagi pipeline prapemrosesan eksternal yang sama:

1. Buka gambar dan konversi ke RGB.
2. Resize ke `96 × 96` piksel menggunakan `PIL.Image.Resampling.LANCZOS`.
3. Konversi ke array NumPy `float32`.
4. Normalisasi piksel dengan `pixel / 255.0` ke rentang `[0, 1]`.

**Catatan MobileNetV2:** model MobileNetV2 yang tersimpan sudah menyertakan lapisan prapemrosesan internal:

```python
x = layers.Lambda(preprocess_input)(inputs * 255.0)
```

API mengirimkan gambar yang sudah dinormalisasi ke `[0, 1]` dan **tidak** memanggil `mobilenet_v2.preprocess_input` lagi untuk menghindari prapemrosesan ganda.

### Augmentasi Data

Augmentasi hanya diterapkan pada training split menggunakan `ImageDataGenerator`, dan hanya untuk eksperimen Augmented. Gambar validation dan testing tidak pernah diaugmentasi.

| Parameter | Nilai |
|---|---:|
| `rotation_range` | 8° |
| `width_shift_range` | 0.08 |
| `height_shift_range` | 0.08 |
| `zoom_range` | 0.10 |
| `fill_mode` | `nearest` |

---

## 🏗️ Arsitektur Model

### 1. Custom CNN (Dari Nol)

Custom CNN adalah jaringan sekuensial ringkas yang dilatih sepenuhnya dari nol pada training split SIGNIFY. Model ini tidak menggunakan bobot pretrained.

```text
Input (96 × 96 × 3)
  └─ Conv2D(32, 3×3, ReLU, padding="same") → BatchNormalization → MaxPooling2D(2×2)
  └─ Conv2D(64, 3×3, ReLU, padding="same") → BatchNormalization → MaxPooling2D(2×2)
  └─ Conv2D(128, 3×3, ReLU, padding="same") → BatchNormalization → MaxPooling2D(2×2)
  └─ Flatten (18,432 fitur)
  └─ Dense(128, ReLU)
  └─ Dropout(0.5)
  └─ Dense(3, Softmax)
```

| Properti | Nilai |
|---|---:|
| Bentuk input | `(96, 96, 3)` |
| Blok konvolusi | 3 (`32 → 64 → 128` filter) |
| Normalisasi | BatchNormalization setelah setiap Conv2D |
| Pooling | MaxPooling2D `2×2` setelah setiap blok |
| Classifier | Flatten → Dense(128) → Dropout(0.5) → Dense(3, softmax) |
| Total parameter | 2,453,955 |
| Parameter trainable | 2,453,507 |
| Parameter non-trainable | 448 |

### 2. MobileNetV2 (Base ImageNet Dibekukan)

MobileNetV2 digunakan sebagai **feature extractor yang dibekukan** dengan bobot pretrained ImageNet. Base model diatur ke `base_model.trainable = False`; tidak ada tahap fine-tuning dalam eksperimen ini.

```text
Input (96 × 96 × 3)
  └─ Multiply by 255.0 → Lambda(MobileNetV2 preprocess_input)
  └─ MobileNetV2 (weights="imagenet", include_top=False, alpha=1.0) — dibekukan
  └─ GlobalAveragePooling2D (1,280 fitur)
  └─ Dense(128, ReLU)
  └─ Dropout(0.3)
  └─ Dense(3, Softmax)
```

| Properti | Nilai |
|---|---:|
| Bentuk input | `(96, 96, 3)` |
| Base model | Keras `MobileNetV2`, bobot ImageNet, `include_top=False` |
| Parameter base model | 2,257,984 (dibekukan) |
| Classification head | GlobalAveragePooling2D → Dense(128) → Dropout(0.3) → Dense(3, softmax) |
| Total parameter | 2,422,339 |
| Parameter trainable | 164,355 |
| Parameter non-trainable | 2,257,984 |
| Strategi transfer | Feature extraction saja (base dibekukan) |

Model yang tersimpan sudah berisi lapisan `Lambda(preprocess_input)`. Prapemrosesan eksternal tetap RGB → 96 × 96 LANCZOS → `/255.0`.

### Konfigurasi Pelatihan

| Pengaturan | Custom CNN | MobileNetV2 |
|---|---|---|
| Optimizer | Adam, learning rate `0.001` | Adam, learning rate `0.001` |
| Loss | Sparse categorical cross-entropy | Sparse categorical cross-entropy |
| Batch size | 32 | 32 |
| Epoch maksimum | 30 | 30 |
| Early stopping | `val_loss`, patience 7, restore best weights | Sama |
| Learning-rate reduction | `val_loss`, factor 0.5, patience 3, min `1e-5` | Sama |
| Model checkpoint | `val_loss` terbaik | `val_loss` terbaik |

Eksperimen dijalankan di lingkungan notebook (TensorFlow 2.22.0 / Keras 3.12.4); runtime backend menggunakan TensorFlow 2.16.1 untuk memuat model yang tersimpan.

---

## 🧪 Skenario Pelatihan

### Matriks Eksperimen

```mermaid
flowchart TB
    D[Subset GTSRB: 6,630 gambar] --> O[Data training Original<br/>4,641 gambar, tanpa augmentasi]
    D --> A[Data training Augmented<br/>4,641 gambar + augmentasi on-the-fly]
    O --> E1[E1 · Custom CNN Original]
    O --> E3[E3 · MobileNetV2 Original]
    A --> E2[E2 · Custom CNN Augmented]
    A --> E4[E4 · MobileNetV2 Augmented]
```

| Eksperimen | Arsitektur | Data Pelatihan | Augmentasi | File Model |
|---|---|---|---|---|
| E1 | Custom CNN | Original | Tidak | `custom_cnn_original.keras` |
| E2 | Custom CNN | Augmented | Ya | `custom_cnn_augmented.keras` |
| E3 | MobileNetV2 | Original | Tidak | `mobilenetv2_original.keras` |
| E4 | MobileNetV2 | Augmented | Ya | `mobilenetv2_augmented.keras` |

Semua file model berada di `notebooks/backend/models/` bersama file JSON kalibrasi OOD per model. Backend memuat model secara lazy dan menyimpannya di cache; mengganti model tidak memerlukan restart API.

### Original vs Augmented

- **Original**: eksperimen dilatih pada training split hasil prapemrosesan tanpa augmentasi.
- **Augmented**: eksperimen dilatih pada split yang sama dengan augmentasi geometris on-the-fly (`rotation_range=8`, shift `0.08`, zoom `0.10`, `fill_mode="nearest"`).
- Kedua skenario dievaluasi pada test split **non-augmented** yang sama (995 gambar) untuk mengisolasi efek augmentasi terhadap generalisasi.

---

## 📈 Perbandingan Performa

### Metrik Keseluruhan

Semua metrik klasifikasi dihitung pada test split 995 gambar. Precision, recall, dan F1-score adalah **rata-rata makro** dari tiga kelas. Nilai persis tanpa pembulatan disimpan di [`results/model_evaluation.csv`](results/model_evaluation.csv).

| Model | Accuracy | Precision | Recall | F1-Score | Parameter | Epoch | Waktu Training* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Custom CNN Original** | **99.90%** | **99.90%** | **99.90%** | **99.90%** | 2,453,955 | 29 | 13.34 min |
| Custom CNN Augmented | 99.80% | 99.80% | 99.80% | 99.80% | 2,453,955 | 20 | 9.89 min |
| MobileNetV2 Augmented | 97.39% | 97.46% | 97.41% | 97.42% | 2,422,339 | 21 | 5.26 min |
| MobileNetV2 Original | 97.29% | 97.32% | 97.32% | 97.32% | 2,422,339 | 27 | 5.30 min |

\* Waktu training diambil langsung dari output notebook (diukur pada mesin eksperimen tanpa akselerasi GPU). Waktu wall-clock dapat berbeda tergantung perangkat keras.

![Perbandingan metrik empat model pada data uji](docs/images/model-comparison.png)

### Perbandingan Akurasi

```text
Perbandingan akurasi uji (panjang batang diskalakan antara 90% dan 100%)

Custom CNN Original   ████████████████████████████████████████ 99.90%
Custom CNN Augmented  ███████████████████████████████████████▌ 99.80%
MobileNetV2 Augmented ██████████████████████████████          97.39%
MobileNetV2 Original  █████████████████████████████           97.29%
```

### Kurva Pelatihan

Kurva epoch-by-epoch untuk keempat eksperimen ditampilkan secara interaktif di halaman **Model Analytics**. Grafik statis di bawah merangkum akurasi training dan validation dari riwayat yang tercatat:

![Kurva akurasi training dan validation untuk empat eksperimen](docs/images/training-curves.png)

**Ringkasan epoch terakhir yang tercatat:**

| Model | Akurasi Training | Akurasi Validation | Loss Training | Loss Validation |
|---|---:|---:|---:|---:|
| Custom CNN Original (epoch 29) | 99.98% | 99.70% | 0.0007 | 0.0052 |
| Custom CNN Augmented (epoch 20) | 99.70% | 99.80% | 0.0094 | 0.0150 |
| MobileNetV2 Original (epoch 27) | 99.91% | 97.28% | 0.0029 | 0.0785 |
| MobileNetV2 Augmented (epoch 21) | 98.99% | 95.77% | 0.0358 | 0.1169 |

### Analisis Model Terbaik

- **Custom CNN Original adalah model terbaik** pada test split dengan **akurasi 99.90%** dan hanya **1 kesalahan klasifikasi dari 995 gambar**.
- Custom CNN konvergen dengan cepat: akurasi validation mencapai 99.3% pada epoch 7 dan loss validation terbaik 0.0028 pada epoch 22.
- **Augmentasi sedikit menurunkan akurasi uji Custom CNN** (99.90% → 99.80%, dua kesalahan dibanding satu) tetapi **sedikit meningkatkan MobileNetV2** (97.29% → 97.39%).
- Base MobileNetV2 yang dibekukan mempertahankan sekitar 2.26M parameter tanpa perubahan, dan head kecil yang dilatih mencapai ~97.3–97.4%. Custom CNN yang dilatih end-to-end pada domain target tampil lebih baik pada tugas tiga kelas ini.
- Semua model mengklasifikasikan **Yield** dengan sempurna (324/324); kesalahan terpusat antara kelas batas kecepatan yang mirip secara visual.
- Evaluasi menggunakan satu stratified hold-out split; tidak ada k-fold cross-validation atau evaluasi berulang dengan beberapa seed.

---

## 🔬 Evaluasi Mendetail

### Laporan Klasifikasi

Semua metrik di bawah dihitung pada test split 995 gambar. Nilai support adalah 333, 338, dan 324 untuk Batas Kecepatan 30, Batas Kecepatan 50, dan Yield.

**Custom CNN Original**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Batas Kecepatan 30 km/jam | 100.00% | 99.70% | 99.85% | 333 |
| Batas Kecepatan 50 km/jam | 99.71% | 100.00% | 99.85% | 338 |
| Yield | 100.00% | 100.00% | 100.00% | 324 |
| **Rata-rata makro** | **99.90%** | **99.90%** | **99.90%** | **995** |

**Custom CNN Augmented**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Batas Kecepatan 30 km/jam | 99.70% | 99.70% | 99.70% | 333 |
| Batas Kecepatan 50 km/jam | 99.70% | 99.70% | 99.70% | 338 |
| Yield | 100.00% | 100.00% | 100.00% | 324 |
| **Rata-rata makro** | **99.80%** | **99.80%** | **99.80%** | **995** |

**MobileNetV2 Original**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Batas Kecepatan 30 km/jam | 96.08% | 95.80% | 95.94% | 333 |
| Batas Kecepatan 50 km/jam | 95.87% | 96.15% | 96.01% | 338 |
| Yield | 100.00% | 100.00% | 100.00% | 324 |
| **Rata-rata makro** | **97.32%** | **97.32%** | **97.32%** | **995** |

**MobileNetV2 Augmented**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Batas Kecepatan 30 km/jam | 97.82% | 94.29% | 96.02% | 333 |
| Batas Kecepatan 50 km/jam | 94.57% | 97.93% | 96.22% | 338 |
| Yield | 100.00% | 100.00% | 100.00% | 324 |
| **Rata-rata makro** | **97.46%** | **97.41%** | **97.42%** | **995** |

### Confusion Matrix

Baris adalah kelas aktual; kolom adalah kelas prediksi.

![Confusion matrix empat eksperimen pada data uji](docs/images/confusion-matrices.png)

**Custom CNN Original**

| Aktual \ Prediksi | Batas Kecepatan 30 | Batas Kecepatan 50 | Yield |
|---|---:|---:|---:|
| Batas Kecepatan 30 | 332 | 1 | 0 |
| Batas Kecepatan 50 | 0 | 338 | 0 |
| Yield | 0 | 0 | 324 |

**Custom CNN Augmented**

| Aktual \ Prediksi | Batas Kecepatan 30 | Batas Kecepatan 50 | Yield |
|---|---:|---:|---:|
| Batas Kecepatan 30 | 332 | 1 | 0 |
| Batas Kecepatan 50 | 1 | 337 | 0 |
| Yield | 0 | 0 | 324 |

**MobileNetV2 Original**

| Aktual \ Prediksi | Batas Kecepatan 30 | Batas Kecepatan 50 | Yield |
|---|---:|---:|---:|
| Batas Kecepatan 30 | 319 | 14 | 0 |
| Batas Kecepatan 50 | 13 | 325 | 0 |
| Yield | 0 | 0 | 324 |

**MobileNetV2 Augmented**

| Aktual \ Prediksi | Batas Kecepatan 30 | Batas Kecepatan 50 | Yield |
|---|---:|---:|---:|
| Batas Kecepatan 30 | 314 | 19 | 0 |
| Batas Kecepatan 50 | 7 | 331 | 0 |
| Yield | 0 | 0 | 324 |

### Analisis per Kelas

- **Yield**: diklasifikasikan sempurna oleh keempat model (324/324 benar), dengan precision, recall, dan F1-score 100%.
- **Batas Kecepatan 30 km/jam**: precision dan recall terbaik pada Custom CNN Original (100.00% precision, 99.70% recall). MobileNetV2 Original mencapai 96.08% precision / 95.80% recall; MobileNetV2 Augmented meningkatkan precision menjadi 97.82% tetapi menurunkan recall menjadi 94.29%.
- **Batas Kecepatan 50 km/jam**: Custom CNN Original mencapai recall 100.00%; Custom CNN Augmented memiliki precision/recall seimbang 99.70%. MobileNetV2 Augmented mencapai recall 97.93% tetapi precision turun ke 94.57% karena 19 gambar Batas Kecepatan 30 diprediksi sebagai Batas Kecepatan 50.
- **Konsentrasi kesalahan**: semua kesalahan klasifikasi terjadi antara Batas Kecepatan 30 dan Batas Kecepatan 50. Kedua rambu memiliki bentuk lingkaran dan tata letak merah/putih/hitam yang mirip sehingga lebih sulit dipisahkan pada resolusi 96 × 96.
- **Pola confusion**: Custom CNN Original membuat 1 kesalahan (SL30 → SL50); Custom CNN Augmented membuat 2 kesalahan (satu di tiap arah); MobileNetV2 Original membuat 27 kesalahan (14 SL30 → SL50, 13 SL50 → SL30); MobileNetV2 Augmented membuat 26 kesalahan, condong ke SL30 → SL50 (19 vs 7).

### Catatan Evaluasi

- **Sumber kebenaran**: metrik saat ini disimpan di [`results/model_evaluation.csv`](results/model_evaluation.csv) dan disinkronkan dengan `notebooks/backend/app/model_registry.py` serta `notebooks/frontend/src/data/evaluation.ts`.
- **Artefak historis**: `notebooks/src/05_model_evaluation.ipynb` dan `results/01_data_exploration.html` masih menyimpan output notebook lama dengan nilai metrik yang sudah usang dan tidak digunakan oleh runtime. Gunakan tabel di README ini atau `results/model_evaluation.csv` untuk pelaporan.
- **Visualisasi**: screenshot aplikasi live dan grafik statis tersedia di `docs/images/`. Grafik interaktif (kurva pelatihan, perbandingan metrik, dan confusion matrix) dirender di halaman **Model Analytics** dari `evaluation.ts`; grafik statis README dibuat dari data yang sama.
- **Definisi metrik**: accuracy adalah prediksi benar / 995; precision, recall, dan F1-score adalah rata-rata makro dari tiga kelas; baris confusion matrix adalah aktual dan kolom adalah prediksi.
- Metodologi lengkap didokumentasikan di [`docs/methodology.md`](docs/methodology.md) dan [`docs/model_evaluation.md`](docs/model_evaluation.md).

---

## 🧭 Deteksi Tidak Dikenal (OOD)

Deteksi Tidak Dikenal adalah fitur inti SIGNIFY. Classifier biasa selalu memaksa gambar masuk ke salah satu dari tiga kelas yang dikenal; SIGNIFY menambahkan jalur penolakan agar gambar yang tidak berasal dari distribusi rambu yang dipelajari dapat dikembalikan sebagai **`Unknown / Tidak Dikenali`** alih-alih prediksi percaya diri yang menyesatkan.

### Perbedaan Deteksi OOD dengan Klasifikasi

| Aspek | Klasifikasi Standar | Deteksi Tidak Dikenal / OOD SIGNIFY |
|---|---|---|
| Output | Selalu salah satu dari 3 kelas yang dikenal | Salah satu dari 3 kelas **atau** `Unknown / Tidak Dikenali` |
| Keputusan | `argmax(softmax)` | Pre-filter ImageNet + confidence threshold + probability margin + feature-space distance |
| Penanganan objek asing | Dipaksa masuk ke kelas yang dikenal | Ditolak sebelum inferensi atau ditandai `UNKNOWN` |
| Mode kegagalan yang diatasi | Tidak ada | Softmax yang terlalu percaya diri pada input tak dikenal |

Implementasi ini adalah **detektor OOD Hybrid** berbasis softmax confidence, probability margin, dan feature-space distance ke centroid kelas. Implementasi ini tidak menggunakan Mahalanobis distance, Energy Score, atau OpenMax.

### Alur Deteksi

```mermaid
flowchart TB
    U[Unggah gambar] --> V{Validasi model_id,<br/>tipe gambar, dan ukuran ≤ 10 MB}
    V -->|Tidak valid| E[HTTP 400 / 415]
    V -->|Valid| F[Pre-filter ImageNet<br/>MobileNetV2 ImageNet, 224×224]
    F -->|REJECTED| R1[Unknown / Tidak Dikenali<br/>model_executed=false<br/>ood_status=SKIPPED]
    F -->|PASSED atau UNAVAILABLE| L[Muat model terpilih +<br/>kalibrasi OOD per model]
    L --> P[Prapemrosesan: RGB, 96×96 LANCZOS, /255]
    P --> I[Inferensi softmax]
    I --> C{Confidence ≥ threshold?}
    C -->|Tidak| R2[UNKNOWN · OOD REJECTED]
    C -->|Ya| M{Probability margin ≥ threshold?}
    M -->|Tidak| R2
    M -->|Ya| D{Feature distance ≤ threshold kelas?}
    D -->|Tidak| R2
    D -->|Ya| A[RECOGNIZED · OOD PASSED]
```

**Lapisan 1 — Pre-filter ImageNet** (`notebooks/backend/app/imagenet_filter.py`):

- Menggunakan Keras `MobileNetV2(weights="imagenet", include_top=True)` yang dimuat secara lazy satu kali.
- Melakukan resize upload ke `224 × 224` dengan resampling bilinear dan menerapkan `preprocess_input` MobileNetV2.
- Memiliki blacklist 464 ID kelas ImageNet yang mencakup objek asing (hewan, kendaraan, furnitur, bangunan, peralatan rumah tangga). Label ImageNet terkait rambu seperti `street_sign`, `traffic_light`, dan `parking_meter` tidak masuk blacklist.
- Menolak hanya jika kelas top-1 ImageNet ada dalam blacklist **dan** total massa probabilitas kelas blacklist minimal `IMAGENET_FILTER_THRESHOLD` (default `0.60`).
- `PASSED` atau `UNAVAILABLE` dilanjutkan ke classifier terpilih dan Hybrid OOD. `REJECTED` mengembalikan `status="UNKNOWN"`, `model_executed=false`, dan `ood_status="SKIPPED"`.

**Lapisan 2 — Hybrid OOD** (`notebooks/backend/app/ood.py`):

1. **Softmax confidence**: probabilitas top-1 × 100, dibandingkan dengan `confidence_threshold` (default `70%`).
2. **Probability margin**: `(top-1 − top-2) × 100`, dibandingkan dengan `margin_threshold` (default `10` poin persentase).
3. **Feature-space distance**: global max pooling atas feature map 4-D terakhir menghasilkan vektor fitur; jarak Euclidean ke centroid **kelas prediksi** dibandingkan dengan ambang jarak yang dikalibrasi untuk kelas tersebut.

Gambar ditandai `RECOGNIZED` hanya jika **ketiga kondisi** lolos. Jika salah satu gagal, gambar dikembalikan sebagai `Unknown / Tidak Dikenali` dengan `status="UNKNOWN"` dan kondisi yang gagal dicantumkan di `rejection_reasons`.

### Ambang Batas dan Kalibrasi

Kalibrasi dihitung per model menggunakan training split untuk centroid kelas dan validation split untuk ambang jarak:

- Centroid kelas: rata-rata vektor fitur setiap kelas pada **training** split.
- Ambang jarak: **persentil ke-95** jarak fitur validation per kelas.
- Data kalibrasi menyimpan `model_file`, `model_sha256`, `feature_layer`, `feature_pooling`, `feature_dim`, urutan kelas, centroid, ambang jarak, dan metadata kalibrasi.
- Saat dimuat, backend memverifikasi nama file model, checksum SHA256, dan daftar kelas. Kalibrasi yang hilang atau tidak cocok mengembalikan HTTP 503 dan tidak pernah melakukan fallback ke kalibrasi model lain.
- Override tersedia melalui `UNKNOWN_THRESHOLD`, `UNKNOWN_MARGIN_THRESHOLD`, dan `OOD_DISTANCE_SCALE`.

| Model | File Kalibrasi | Lapisan Fitur | Dimensi Fitur | Ambang Jarak (SL30, SL50, Yield) |
|---|---|---|---:|---:|
| Custom CNN Original | `ood_calibration_custom_cnn_original.json` | `max_pooling2d_11` | 128 | 51.04, 54.97, 38.58 |
| Custom CNN Augmented | `ood_calibration_custom_cnn_augmented.json` | `max_pooling2d_14` | 128 | 75.16, 97.99, 53.62 |
| MobileNetV2 Original | `ood_calibration_mobilenetv2_original.json` | `mobilenetv2_1.00_96` | 1280 | 1.78, 2.04, 1.69 |
| MobileNetV2 Augmented | `ood_calibration_mobilenetv2_augmented.json` | `mobilenetv2_1.00_96` | 1280 | 1.78, 2.04, 1.69 |

Ambang confidence universal: `70.0%`; ambang probability margin: `10.0` poin persentase; persentil ambang jarak: `95.0`. Skrip kalibrasi adalah [`scripts/calibrate_ood.py`](notebooks/backend/scripts/calibrate_ood.py) dan [`scripts/evaluate_ood.py`](notebooks/backend/scripts/evaluate_ood.py).

### Contoh Diterima vs Ditolak

Contoh dari `results/ood_external_predictions.csv` menggunakan **Custom CNN Original**:

| Gambar | Kelas Top-1 | Status | Confidence | Margin | Feature Distance | Ambang Jarak | Alasan |
|---|---|---|---:|---:|---:|---:|---|
| `external_test/yield/contoh.jpeg` | Yield | `RECOGNIZED` | 100.00% | 100.00 | 28.87 | 38.58 | — |
| `external_test/speed_limit_30/contoh.png` | Batas Kecepatan 30 km/jam | `RECOGNIZED` | 100.00% | 100.00 | 41.47 | 51.04 | — |
| `external_test/unknown/contoh2.jpg` | Batas Kecepatan 50 km/jam | `UNKNOWN` | 100.00% | 100.00 | 72.90 | 54.97 | Jarak fitur melebihi ambang |
| `external_test/unknown/stop.jpg` | Yield | `UNKNOWN` | 100.00% | 100.00 | 55.34 | 38.58 | Jarak fitur melebihi ambang |

Kedua gambar unknown menunjukkan mengapa detektor ini disebut **hybrid**: meskipun confidence dan margin mendekati 100%, keduanya ditolak karena jarak fitur melebihi ambang per kelas yang dikalibrasi. Untuk **Custom CNN Augmented**, `unknown/stop.jpg` ditolak karena confidence (44.95% < 70%), sedangkan `unknown/contoh2.jpg` diterima sebagai Batas Kecepatan 50 km/jam — menunjukkan bahwa deteksi OOD bersifat probabilistik dan tidak sempurna.

![Contoh prediksi eksternal menggunakan Custom CNN Original](docs/images/external-test-examples.png)

### Ringkasan Evaluasi OOD

Hanya kedua model Custom CNN yang memiliki laporan JSON evaluasi OOD khusus di repositori:

| Model | Test Known Internal | Recognized | Rejected | FRR | Accuracy pada Known yang Diterima | External Known Recognized | External Known Accuracy | External Unknown Rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN Original | 995 | 954 | 41 | 4.12% | 99.90% | 4/4 | 75.00% | 2/2 |
| Custom CNN Augmented | 995 | 957 | 38 | 3.82% | 99.90% | 4/4 | 100.00% | 1/2 |

Sumber: [`results/ood_evaluation.json`](results/ood_evaluation.json), [`results/ood_evaluation_custom_cnn_augmented.json`](results/ood_evaluation_custom_cnn_augmented.json), dan file CSV prediksi eksternal di `results/`. File kalibrasi tersedia untuk kedua model MobileNetV2, tetapi tidak ada JSON evaluasi OOD MobileNetV2 terpisah.

### Keterbatasan OOD

- Dataset uji eksternal hanya berisi 6 gambar (4 known, 2 unknown), sehingga metrik OOD eksternal bersifat ilustratif dan bukan benchmark statistik yang kuat.
- Himpunan unknown eksternal berisi satu gambar near-OOD dan satu far-OOD; belum mencakup variasi luas seperti ban, ruangan, kendaraan, dan objek lainnya.
- Ambang jarak persentil ke-95 sengaja menolak sekitar 5% data validation known (FRR internal).
- Model dapat sangat overconfident pada input OOD; feature-space distance menjadi sinyal penolakan utama pada kasus tersebut.
- Distribusi confidence dan margin pada validation jenuh mendekati 100%, sehingga ambang operasional dipertahankan pada 70% confidence dan 10 poin persentase margin.
- Semua prediksi, keputusan filter, dan kalibrasi OOD bersifat probabilistik dan tidak menjamin deteksi yang sempurna.

---

## 🎨 Fitur Utama

| Fitur | Halaman / Endpoint | Deskripsi |
|---|---|---|
| **Dashboard Ikhtisar** | `/` | Ringkasan proyek, kartu dataset, peringkat model, pipeline inferensi tiga langkah, dan status sistem. |
| **Klasifikasi Gambar** | `/recognition-studio` | Unggah satu gambar PNG, JPG, JPEG, atau WEBP (maksimal 10 MB) dan dapatkan prediksi, confidence, probabilitas, serta diagnostik. |
| **Pemilihan Model** | `/recognition-studio` | Ganti antara empat model saat runtime melalui `model_id`; model dimuat secara lazy dan di-cache. |
| **Diagnostik Pre-Filter ImageNet** | `/recognition-studio` | Menampilkan status filter (`PASSED` / `REJECTED` / `UNAVAILABLE`), label ImageNet teratas, confidence, dan alasan. |
| **Deteksi Tidak Dikenal** | `/recognition-studio` | Menampilkan confidence score, probability margin, feature distance, ambang, dan alasan penolakan. |
| **Perbandingan Model** | `/model-analytics` | Membandingkan keempat eksperimen menggunakan accuracy, precision, recall, F1-score, dan metrik per kelas. |
| **Analitik Pelatihan** | `/model-analytics` | Kurva akurasi/loss training dan validation interaktif serta confusion matrix untuk setiap eksperimen. |
| **Penjelajah Dataset** | `/dataset-explorer` | Total dataset, distribusi kelas, jumlah split train/validation/test, pengaturan augmentasi, dan langkah prapemrosesan. |
| **Monitor Status Backend** | Sidebar | Polling `/api/health` untuk menampilkan konektivitas API, ketersediaan model, dan kesiapan kalibrasi OOD. |
| **Integrasi REST API** | FastAPI | Endpoint untuk health, metadata model, ringkasan dataset, dan prediksi dengan multipart upload. |

> Riwayat prediksi, prediksi batch, akun pengguna, dan persistensi database **tidak diimplementasikan** pada aplikasi saat ini.

---

## 🚀 Instalasi

### Prasyarat

- **Git** dan **Git LFS** (file model `.keras` disimpan dengan Git LFS)
- **Python 3.10** (terverifikasi dengan Python 3.10.11)
- **Node.js 20** dan **npm** (terverifikasi dengan Node v20.20.1 dan npm 10.8.2)

### Clone Repositori

```bash
git clone https://github.com/afllaabdi/traffic-sign-classification.git
cd traffic-sign-classification
git lfs install
git lfs pull
```

Pastikan `notebooks/backend/models/` berisi empat file `.keras` dan empat file `ood_calibration_*.json` setelah menarik objek LFS.

### Setup Backend

Gunakan virtual environment Python 3.10 khusus. `requirements.txt` di root adalah legacy full experiment freeze dan **tidak boleh** diinstal ke environment backend.

```powershell
cd notebooks/backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Di macOS/Linux, aktifkan dengan `source .venv/bin/activate`.

Dependensi backend yang dipatok di [`notebooks/backend/requirements.txt`](notebooks/backend/requirements.txt): FastAPI 0.115.6, Uvicorn 0.34.0, python-multipart 0.0.20, TensorFlow 2.16.1, NumPy 1.26.4, dan Pillow 11.0.0.

### Setup Frontend

Buka terminal kedua di root repositori:

```powershell
cd notebooks/frontend
npm install
Copy-Item .env.local.example .env.local
```

Di macOS/Linux, gunakan `cp .env.local.example .env.local`. File contoh menetapkan `NEXT_PUBLIC_API_URL=http://127.0.0.1:8000`.

### Opsional: Notebook dan Dataset

Dataset GTSRB mentah tidak disimpan di Git. Untuk mereproduksi eksperimen di environment **terpisah**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:GTSRB_DATASET_ROOT = "path\to\gtsrb"
jupyter notebook
```

Jalankan [`download_dataset.ipynb`](download_dataset.ipynb) untuk mengunduh GTSRB melalui `kagglehub`, lalu jalankan notebook secara berurutan: `01_data_exploration.ipynb` → `02_data_preprocessing.ipynb` → `03_custom_cnn.ipynb` / `04_mobilenetv2.ipynb` → `05_model_evaluation.ipynb` / `06_external_testing.ipynb`. `requirements.txt` di root adalah legacy full freeze untuk environment notebook/eksperimen.

---

## 💻 Penggunaan

### Menjalankan Secara Lokal

**Terminal 1 — Backend (FastAPI + Uvicorn):**

```powershell
cd notebooks/backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- URL dasar API: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`

**Terminal 2 — Frontend (Next.js):**

```powershell
cd notebooks/frontend
npm run dev
```

- URL frontend: `http://localhost:3000`

### Endpoint API

| Metode | Endpoint | Deskripsi |
|---|---|---|
| `GET` | `/api/health` | Status API, model default, ID model yang tersedia, dan status kalibrasi OOD. |
| `GET` | `/api/models` | Metadata, ketersediaan, dan status kalibrasi untuk keempat model. |
| `GET` | `/api/dataset` | Total gambar, kelas, ukuran split, dan distribusi per kelas. |
| `POST` | `/api/predict` | Unggah gambar, jalankan pre-filter ImageNet, model terpilih, dan Hybrid OOD. |

`POST /api/predict` menerima `multipart/form-data` dengan:

- `file`: file gambar — PNG, JPG, JPEG, atau WEBP, maksimal 10 MB.
- `model_id` (opsional): `custom_cnn_original` (default), `custom_cnn_augmented`, `mobilenetv2_original`, atau `mobilenetv2_augmented`. Dapat dikirim sebagai form field atau parameter query `?model_id=`.

Kode status umum: `400` model_id/file/gambar tidak valid, `415` content type bukan gambar, `503` model atau kalibrasi hilang/tidak cocok atau inferensi gagal.

### Contoh API

```bash
curl -X POST "http://127.0.0.1:8000/api/predict" \
  -F "file=@external_test/speed_limit_30/contoh.png" \
  -F "model_id=custom_cnn_original"
```

Di Windows PowerShell, gunakan `curl.exe` alih-alih `curl`. Respons yang diringkas:

```json
{
  "success": true,
  "prediction": "Speed Limit 30 km/h",
  "status": "RECOGNIZED",
  "confidence": 100.0,
  "probabilities": {
    "Speed Limit 30 km/h": 100.0,
    "Speed Limit 50 km/h": 0.0,
    "Yield": 0.0
  },
  "ood_status": "PASSED",
  "model_executed": true,
  "model_id": "custom_cnn_original",
  "note": "Hybrid OOD detection menggabungkan softmax confidence, probability margin, dan feature-space distance. Hasil bersifat probabilistik dan tidak menjamin deteksi sempurna."
}
```

Perintah pemeliharaan OOD opsional (jalankan dari `notebooks/backend`):

```powershell
python scripts/calibrate_ood.py --model models/custom_cnn_original.keras
python scripts/evaluate_ood.py --model models/custom_cnn_original.keras
```

### Environment Variable

| Variabel | Cakupan | Default | Fungsi |
|---|---|---|---|
| `NEXT_PUBLIC_API_URL` | Frontend | `http://127.0.0.1:8000` | URL dasar backend FastAPI. |
| `MODELS_DIR` | Backend | `notebooks/backend/models` | Direktori berisi model `.keras` dan JSON kalibrasi OOD. |
| `OOD_CALIBRATION_DIR` | Backend | `MODELS_DIR` | Direktori kalibrasi terpisah opsional. |
| `IMAGENET_FILTER_THRESHOLD` | Backend | `0.60` | Massa probabilitas minimum kelas blacklist untuk penolakan pre-filter. |
| `UNKNOWN_THRESHOLD` | Backend | Nilai kalibrasi; fallback `70` | Override opsional untuk ambang confidence. |
| `UNKNOWN_MARGIN_THRESHOLD` | Backend | Nilai kalibrasi; fallback `10` | Override opsional untuk ambang probability margin. |
| `OOD_DISTANCE_SCALE` | Backend | `1.0` | Pengali untuk ambang jarak fitur terkalibrasi. |
| `MODEL_PATH` | Skrip backend | `MODELS_DIR/custom_cnn_original.keras` | Path model default untuk skrip kalibrasi/evaluasi. |
| `GTSRB_DATASET_ROOT` | Notebook | Path cache `kagglehub` | Lokasi dataset GTSRB yang sudah diunduh. |

Backend tidak memuat file `.env` secara otomatis; atur variabel di shell sebelum menjalankan Uvicorn. Frontend membaca `.env.local`.

---

## 🌐 Demo Langsung

**Aplikasi live:** [https://signify.fla.my.id](https://signify.fla.my.id)

Antarmuka aplikasi live saat ini menggunakan bahasa Inggris. Aplikasi yang dideploy memungkinkan Anda:

- Mengunggah gambar rambu lalu lintas dan mengklasifikasikannya menggunakan salah satu dari empat model.
- Melihat probabilitas kelas, confidence, dan metadata model.
- Memeriksa diagnostik pre-filter ImageNet dan Hybrid OOD, termasuk gambar unknown yang ditolak.
- Menjelajahi distribusi dataset, langkah prapemrosesan, dan pengaturan augmentasi.
- Membandingkan metrik model, kurva pelatihan, dan confusion matrix di halaman Model Analytics.

![Halaman Model Analytics pada aplikasi SIGNIFY](docs/images/live-model-analytics.png)

---

## 📁 Struktur Proyek

```text
traffic-sign-classification/
├── README.md
├── requirements.txt                  # legacy full freeze environment notebook/eksperimen
├── download_dataset.ipynb            # mengunduh GTSRB melalui kagglehub
├── .gitattributes                    # aturan Git LFS untuk file .keras/.h5
├── .gitignore
├── docs/
│   ├── methodology.md                # dataset, prapemrosesan, augmentasi, protokol evaluasi
│   ├── model_evaluation.md           # metrik, confusion matrix, evaluasi OOD
│   ├── system_architecture.md        # frontend, backend, model registry, kontrak API
│   └── images/                       # screenshot aplikasi live dan grafik evaluasi README
├── external_test/                    # 6 gambar uji eksternal (4 known, 2 unknown)
│   ├── speed_limit_30/
│   ├── speed_limit_50/
│   ├── yield/
│   └── unknown/
├── notebooks/
│   ├── src/                          # notebook eksperimen
│   │   ├── 01_data_exploration.ipynb
│   │   ├── 02_data_preprocessing.ipynb
│   │   ├── 03_custom_cnn.ipynb
│   │   ├── 04_mobilenetv2.ipynb
│   │   ├── 05_model_evaluation.ipynb
│   │   └── 06_external_testing.ipynb
│   ├── backend/
│   │   ├── app/
│   │   │   ├── main.py               # aplikasi FastAPI dan endpoint
│   │   │   ├── config.py             # path, kelas, threshold, env var
│   │   │   ├── model_registry.py     # spesifikasi model, lazy loading, cache
│   │   │   ├── ood.py                # prapemrosesan dan detektor Hybrid OOD
│   │   │   └── imagenet_filter.py    # pre-filter blacklist ImageNet
│   │   ├── models/                   # model .keras kanonis + JSON kalibrasi OOD
│   │   ├── scripts/
│   │   │   ├── calibrate_ood.py      # kalibrasi centroid dan ambang jarak
│   │   │   └── evaluate_ood.py       # evaluasi performa OOD internal dan eksternal
│   │   └── requirements.txt          # dependensi Python backend
│   └── frontend/
│       ├── src/
│       │   ├── app/                  # halaman Next.js App Router
│       │   ├── components/           # UI Ikhtisar, Studio, Analytics, Explorer
│       │   ├── data/evaluation.ts    # metadata evaluasi statis dan riwayat training
│       │   ├── hooks/                # polling status backend
│       │   └── lib/api.ts            # base URL API, tipe, dan fetch helper
│       ├── package.json
│       └── .env.local.example
├── results/
│   ├── model_evaluation.csv
│   ├── ood_evaluation.json           # laporan OOD Custom CNN Original
│   ├── ood_evaluation_custom_cnn_augmented.json
│   ├── ood_external_predictions.csv
│   ├── ood_external_predictions_custom_cnn_augmented.csv
│   └── 01_data_exploration.html      # output eksplorasi historis
├── dataset/                          # manifest split lokal (CSV train/validation/test)
└── models/                           # salinan lokal output model notebook
```

Lokasi model runtime kanonis adalah `notebooks/backend/models/`. Direktori `models/` di root adalah salinan lokal yang digunakan oleh notebook pelatihan.

---

## 🛠️ Teknologi yang Digunakan

| Kategori | Teknologi |
|---|---|
| **Kerangka Deep Learning** | TensorFlow 2.16.1 (runtime backend), Keras, MobileNetV2 (bobot ImageNet), NumPy 1.26.4, Pillow 11.0.0 |
| **Eksperimen & Pemrosesan Data** | TensorFlow 2.22.0 / Keras 3.12.4 (notebook), scikit-learn, pandas, kagglehub, Jupyter Notebook, ImageDataGenerator |
| **Kerangka Backend** | Python 3.10.11, FastAPI 0.115.6, Uvicorn 0.34.0, python-multipart 0.0.20, Pydantic (dependensi FastAPI) |
| **Kerangka Frontend** | Next.js 14.2.15 (App Router), React 18, TypeScript 5, Tailwind CSS 3.4.1, lucide-react 0.468.0, Recharts 2.15.0 |
| **Visualisasi** | Recharts (grafik dashboard interaktif), Matplotlib dan Seaborn (notebook eksperimen) |
| **Database** | Tidak ada — API bersifat stateless; metadata evaluasi tertanam di frontend dan artefak model/kalibrasi disimpan di filesystem |
| **Deployment & Infrastruktur** | Proxmox VE, Ubuntu Server VM, PM2 (frontend), systemd (backend), Nginx, Cloudflare Tunnel, Git LFS |

---

## ☁️ Arsitektur Deployment

Deployment produksi untuk [signify.fla.my.id](https://signify.fla.my.id) berjalan pada satu virtual machine Ubuntu Server yang di-hosting di Proxmox VE. Manifest deployment tidak disertakan dalam repositori ini; diagram di bawah menggambarkan deployment live.

```mermaid
flowchart TB
    U[Browser Pengguna] -->|HTTPS<br/>signify.fla.my.id| CF[Cloudflare Tunnel]
    subgraph PVE[Hypervisor Proxmox VE]
        subgraph VM[Ubuntu Server VM]
            CF --> NX[Reverse Proxy Nginx]
            NX -->|Frontend| PM2[PM2<br/>Next.js]
            NX -->|API| SD[systemd<br/>Uvicorn / FastAPI]
            SD --> ART[Model + JSON kalibrasi OOD<br/>runtime TensorFlow]
        end
    end
```

**Alur request:**

1. Pengguna membuka `https://signify.fla.my.id` di browser.
2. Cloudflare Tunnel meneruskan trafik HTTPS publik ke Ubuntu Server VM tanpa mengekspos VM langsung ke internet.
3. Nginx bertindak sebagai reverse proxy dan meneruskan request ke frontend Next.js atau backend FastAPI.
4. Frontend Next.js dijalankan oleh **PM2**; backend FastAPI berjalan sebagai layanan **systemd** di bawah Uvicorn.
5. Untuk prediksi, frontend memanggil endpoint `/api/predict` backend. Backend memvalidasi upload, menjalankan pre-filter ImageNet, memuat/meng-cache model terpilih beserta kalibrasi OOD-nya, memproses gambar menjadi `96 × 96` RGB, menjalankan inferensi, menerapkan Hybrid OOD, dan mengembalikan JSON diagnostik.
6. Frontend merender kelas prediksi, confidence, probabilitas kelas, status filter, dan diagnostik OOD.

Tidak ada kredensial, token, private key, atau secret server yang disimpan di README ini maupun dokumentasi repositori.

---

## 📚 Referensi

### Dataset

- Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2012). *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition*. Neural Networks, 32, 323–332. https://doi.org/10.1016/j.neunet.2012.02.016
- Halaman benchmark GTSRB: https://benchmark.ini.rub.de/gtsrb_dataset.html
- Dataset Kaggle `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign`: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign

### Arsitektur Model

- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR 2018. https://arxiv.org/abs/1801.04381
- Keras Applications — MobileNetV2: https://keras.io/api/applications/mobilenet/
- Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). *ImageNet: A Large-Scale Hierarchical Image Database*. CVPR 2009. https://doi.org/10.1109/CVPR.2009.5206848

### Alat dan Framework

- Abadi, M., et al. (2016). *TensorFlow: A System for Large-Scale Machine Learning*. OSDI 2016. https://www.usenix.org/system/files/conference/osdi16/osdi16-abadi.pdf
- Dokumentasi FastAPI: https://fastapi.tiangolo.com/
- Dokumentasi Next.js: https://nextjs.org/docs

---

## 👥 Kontributor

- **afllaabdi** — Penulis dan pemilik repositori (seluruh commit di repositori ini).
  - GitHub: [@afllaabdi](https://github.com/afllaabdi)
  - Repositori: [afllaabdi/traffic-sign-classification](https://github.com/afllaabdi/traffic-sign-classification)

Tidak ada kontributor tambahan atau pembimbing yang tercatat dalam riwayat repositori.

---

## 📝 Lisensi

Tidak ada file `LICENSE` di repositori ini, dan tidak ada lisensi open-source yang dideklarasikan. Ini adalah proyek akademik; hubungi pemilik repositori sebelum menggunakan kembali atau mendistribusikan kode, model, atau artefak dataset turunan. Tambahkan file lisensi eksplisit jika proyek akan dipublikasikan sebagai open source.

---

## 📊 Statistik Singkat

<div align="center">

| Metrik | Nilai |
|---|---|
| 🚦 Proyek | SIGNIFY |
| 🧠 Model | 4 |
| 🏗️ Arsitektur | 2 (Custom CNN, MobileNetV2) |
| 🎯 Kelas | 3 (Batas Kecepatan 30, Batas Kecepatan 50, Yield) |
| 🏆 Akurasi Terbaik | 99.90% (Custom CNN Original) |
| 🖼️ Ukuran Gambar Input | 96 × 96 × 3 RGB |
| 📊 Total Gambar | 6,630 |
| 🧪 Gambar Test | 995 |
| 🛡️ Deteksi Tidak Dikenal | Aktif (pre-filter ImageNet + Hybrid OOD) |
| ⚙️ Parameter Model Terbaik | 2,453,955 |

</div>

---

**Terakhir Diperbarui**: Desember 2026
