# Metodologi

Dokumen ini menjelaskan dataset, preprocessing, augmentasi, skenario eksperimen, dan protokol evaluasi yang digunakan oleh SIGNIFY. Proyek ini tidak melakukan pelatihan saat runtime; seluruh hasil klasifikasi yang dilaporkan berasal dari model `.keras` yang tersimpan dan split evaluasi yang ada.

## 1. Sumber Dataset

SIGNIFY menggunakan **German Traffic Sign Recognition Benchmark (GTSRB)** yang diperoleh dari Kaggle melalui identifier dataset `kagglehub`:

```text
meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
```

Notebook pengunduhan adalah [`download_dataset.ipynb`](../download_dataset.ipynb). Proyek memilih gambar dari direktori `Train` GTSRB dan membuat split pelatihan, validasi, serta pengujiannya sendiri.

## 2. Pemilihan Kelas

Hanya tiga kelas GTSRB yang digunakan. Identifier kelas GTSRB asli dipetakan ke label model berbasis nol sebagai berikut:

| ID Kelas GTSRB | Label | Label Model | Total Gambar |
|---:|---|---|---:|
| 1 | Speed Limit 30 km/h | 0 | 2,220 |
| 2 | Speed Limit 50 km/h | 1 | 2,250 |
| 13 | Yield | 2 | 2,160 |
| | **Total** | | **6,630** |

Pemilihan ini diimplementasikan di [`02_data_preprocessing.ipynb`](../notebooks/src/02_data_preprocessing.ipynb) dengan `selected_classes = [1, 2, 13]` dan `CLASS_MAPPING = {1: 0, 2: 1, 13: 2}`.

## 3. Split Dataset

Sebanyak 6.630 gambar terpilih dibagi menggunakan `train_test_split` dari `scikit-learn` dengan stratifikasi dan `random_state=42`:

1. 70% untuk pelatihan dan 30% untuk himpunan sementara.
2. Himpunan sementara dibagi rata menjadi validasi dan pengujian (masing-masing 15%).

| Split | Total | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|---:|
| Training | 4,641 | 1,554 | 1,575 | 1,512 |
| Validation | 994 | 333 | 337 | 324 |
| Testing | 995 | 333 | 338 | 324 |
| **Total** | **6,630** | **2,220** | **2,250** | **2,160** |

Notebook preprocessing memeriksa bahwa tidak ada tumpang tindih antara ketiga split dan bahwa semua file gambar yang tercantum ada. Manifest split dibuat secara lokal di `dataset/processed/train.csv`, `validation.csv`, dan `test.csv`; file-file tersebut dikeluarkan dari Git karena berisi path dataset lokal.

## 4. Preprocessing

Keempat model menggunakan pipeline preprocessing yang sama seperti yang diverifikasi di [`02_data_preprocessing.ipynb`](../notebooks/src/02_data_preprocessing.ipynb), [`03_custom_cnn.ipynb`](../notebooks/src/03_custom_cnn.ipynb), dan [`04_mobilenetv2.ipynb`](../notebooks/src/04_mobilenetv2.ipynb):

1. Buka gambar dan konversi ke RGB.
2. Resize ke `96 × 96` piksel menggunakan `PIL.Image.Resampling.LANCZOS`.
3. Konversi ke array NumPy `float32`.
4. Normalisasi piksel dengan `image / 255.0`, menghasilkan nilai dalam rentang `[0, 1]`.

Bentuk input model adalah `(96, 96, 3)`.

### Catatan preprocessing MobileNetV2

Model MobileNetV2 yang tersimpan sudah memiliki layer preprocessing internal:

```python
x = layers.Lambda(preprocess_input)(inputs * 255.0)
```

Karena itu, API mengirim gambar yang sudah dinormalisasi `[0, 1]` dan **tidak** memanggil `mobilenet_v2.preprocess_input` lagi. Hal ini mencegah preprocessing ganda.

## 5. Augmentasi Data

Augmentasi hanya diterapkan **pada split pelatihan** menggunakan `ImageDataGenerator`:

| Parameter | Nilai |
|---|---:|
| `rotation_range` | 8 derajat |
| `width_shift_range` | 0.08 |
| `height_shift_range` | 0.08 |
| `zoom_range` | 0.10 |
| `fill_mode` | `nearest` |

Gambar validasi dan pengujian tidak diaugmentasi. Konfigurasi augmentasi yang sama digunakan untuk eksperimen Custom CNN Augmented dan MobileNetV2 Augmented.

## 6. Skenario Eksperimen

Empat eksperimen membandingkan dua arsitektur dan dua skenario data:

| Eksperimen | Arsitektur | Data Pelatihan | Augmentasi | File Model |
|---|---|---|---|---|
| E1 | Custom CNN | Original | Tidak | `custom_cnn_original.keras` |
| E2 | Custom CNN | Augmented | Ya | `custom_cnn_augmented.keras` |
| E3 | MobileNetV2 | Original | Tidak | `mobilenetv2_original.keras` |
| E4 | MobileNetV2 | Augmented | Ya | `mobilenetv2_augmented.keras` |

Custom CNN dilatih dari awal (from scratch). Eksperimen MobileNetV2 menggunakan bobot ImageNet pretrained dengan basis konvolusi yang dibekukan dan head klasifikasi baru yang dilatih pada tiga kelas target.

## 7. Konfigurasi Pelatihan

Konfigurasi pelatihan yang ditemukan di notebook adalah:

| Pengaturan | Custom CNN | MobileNetV2 |
|---|---|---|
| Optimizer | Adam, learning rate `0.001` | Adam, learning rate `0.001` |
| Loss | Sparse categorical cross-entropy | Sparse categorical cross-entropy |
| Batch size | 32 | 32 |
| Maksimum epoch | 30 | 30 |
| Early stopping | `val_loss`, patience 7, restore best weights | Sama |
| Pengurangan learning rate | `val_loss`, factor 0.5, patience 3, min `1e-5` | Sama |
| Checkpoint | `val_loss` terbaik | `val_loss` terbaik |

Riwayat yang tercatat di dashboard berisi 29 epoch untuk Custom CNN Original, 20 untuk Custom CNN Augmented, 27 untuk MobileNetV2 Original, dan 21 untuk MobileNetV2 Augmented.

## 8. Protokol Evaluasi

- Metrik klasifikasi dihitung pada **split pengujian held-out sebanyak 995 gambar**.
- Accuracy adalah proporsi gambar yang diklasifikasikan dengan benar.
- Precision, recall, dan F1-score dirata-ratakan secara makro untuk ketiga kelas.
- Confusion matrix menggunakan baris sebagai kelas aktual dan kolom sebagai kelas yang diprediksi.
- Kalibrasi OOD menggunakan split pelatihan untuk centroid dan split validasi untuk threshold jarak fitur persentil ke-95. Split test dan gambar `external_test` tidak digunakan untuk menyesuaikan kalibrasi OOD.

Hasil evaluasi didokumentasikan di [`model_evaluation.md`](model_evaluation.md).

## 9. Catatan Reproduksibilitas

- Notebook menentukan lokasi GTSRB dari variabel environment `GTSRB_DATASET_ROOT`, dengan fallback ke path cache `kagglehub` standar di direktori home pengguna.
- Backend menggunakan file `.keras` dari `notebooks/backend/models/` bersama file JSON kalibrasi OOD per model.
- Direktori `models/` root adalah duplikat lokal yang digunakan oleh notebook pelatihan; direktori ini diabaikan oleh Git agar file biner yang sama tidak disimpan dua kali.
- Tidak ada bobot model, data pelatihan, atau output eksperimen yang dibuat ulang untuk finalisasi dokumentasi.
