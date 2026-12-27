# Evaluasi Model

Dokumen ini merangkum performa klasifikasi aktual dari empat model SIGNIFY yang tersimpan. Semua metrik klasifikasi dihitung pada split pengujian (testing) held-out sebanyak 995 gambar dari kelas GTSRB yang dipilih.

## 1. Model yang Dievaluasi

| Eksperimen | Arsitektur | Skenario | File Model |
|---|---|---|---|
| E1 | Custom CNN | Original | `custom_cnn_original.keras` |
| E2 | Custom CNN | Augmented | `custom_cnn_augmented.keras` |
| E3 | MobileNetV2 | Original | `mobilenetv2_original.keras` |
| E4 | MobileNetV2 | Augmented | `mobilenetv2_augmented.keras` |

Model dimuat dari `notebooks/backend/models/` oleh model registry backend. Tidak ada pelatihan ulang yang dilakukan.

## 2. Definisi Metrik

- **Accuracy**: jumlah gambar yang diklasifikasikan dengan benar dibagi 995 gambar test.
- **Precision**: rata-rata makro precision untuk ketiga kelas.
- **Recall**: rata-rata makro recall untuk ketiga kelas.
- **F1-score**: rata-rata makro harmonic mean dari precision dan recall.

Nilai ditampilkan hingga dua angka desimal; nilai unrounded disimpan di `results/model_evaluation.csv` dan data evaluasi frontend.

## 3. Perbandingan Performa

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Custom CNN Original | 99.90% | 99.90% | 99.90% | 99.90% |
| Custom CNN Augmented | 99.80% | 99.80% | 99.80% | 99.80% |
| MobileNetV2 Original | 97.29% | 97.32% | 97.32% | 97.32% |
| MobileNetV2 Augmented | 97.39% | 97.46% | 97.41% | 97.42% |

Custom CNN Original memiliki accuracy test tertinggi di antara keempat eksperimen. Kedua model Custom CNN mengungguli kedua model MobileNetV2 pada split test tiga kelas ini. Augmentasi sedikit menurunkan accuracy Custom CNN, tetapi sedikit meningkatkan accuracy MobileNetV2.

## 4. Confusion Matrix

Baris menunjukkan kelas aktual; kolom menunjukkan kelas yang diprediksi.

### Custom CNN Original

| Aktual \ Prediksi | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 332 | 1 | 0 |
| Speed Limit 50 | 0 | 338 | 0 |
| Yield | 0 | 0 | 324 |

### Custom CNN Augmented

| Aktual \ Prediksi | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 332 | 1 | 0 |
| Speed Limit 50 | 1 | 337 | 0 |
| Yield | 0 | 0 | 324 |

### MobileNetV2 Original

| Aktual \ Prediksi | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 319 | 14 | 0 |
| Speed Limit 50 | 13 | 325 | 0 |
| Yield | 0 | 0 | 324 |

### MobileNetV2 Augmented

| Aktual \ Prediksi | Speed Limit 30 | Speed Limit 50 | Yield |
|---|---:|---:|---:|
| Speed Limit 30 | 314 | 19 | 0 |
| Speed Limit 50 | 7 | 331 | 0 |
| Yield | 0 | 0 | 324 |

## 5. Analisis dan Interpretasi

- **Yield diklasifikasikan dengan sempurna oleh keempat model** pada split test: seluruh 324 gambar Yield benar.
- **Kesalahan terkonsentrasi antara kedua kelas batas kecepatan.** Speed Limit 30 dan Speed Limit 50 secara visual mirip, terutama pada resolusi input 96 × 96.
- **Custom CNN Original** hanya membuat satu kesalahan: satu gambar Speed Limit 30 diprediksi sebagai Speed Limit 50.
- **Custom CNN Augmented** membuat dua kesalahan: satu Speed Limit 30 → Speed Limit 50 dan satu Speed Limit 50 → Speed Limit 30. Karena itu, model augmented kehilangan 0.10 poin persentase accuracy dibandingkan Custom CNN Original pada split ini.
- **MobileNetV2 Original** membuat 27 kesalahan, hampir merata antara kedua kelas batas kecepatan.
- **MobileNetV2 Augmented** membuat 26 kesalahan dan meningkatkan accuracy sekitar 0.10 poin persentase dibandingkan MobileNetV2 Original, tetapi kesalahannya lebih tidak simetris: 19 gambar Speed Limit 30 diprediksi sebagai Speed Limit 50, sedangkan 7 gambar Speed Limit 50 diprediksi sebagai Speed Limit 30.
- Performa MobileNetV2 yang lebih rendah konsisten dengan penggunaan basis ImageNet pretrained yang dibekukan dan head klasifikasi kecil pada dataset rambu lalu lintas tiga kelas berukuran 96 × 96; Custom CNN dilatih end-to-end pada domain target.

## 6. Artefak Evaluasi OOD

Tersedia dua file JSON evaluasi OOD:

| Model | Known Test Internal | Known Dikenali | Known Ditolak | FRR | Accuracy Known Diterima | Known Eksternal Dikenali | Accuracy Known Eksternal | Unknown Eksternal Ditolak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN Original | 995 | 954 | 41 | 4.12% | 99.90% | 4/4 | 75.00% | 2/2 |
| Custom CNN Augmented | 995 | 957 | 38 | 3.82% | 99.90% | 4/4 | 100.00% | 1/2 |

Sumber file:

- `results/ood_evaluation.json` — Custom CNN Original.
- `results/ood_evaluation_custom_cnn_augmented.json` — Custom CNN Augmented.
- `results/ood_external_predictions.csv` dan `results/ood_external_predictions_custom_cnn_augmented.csv` — prediksi per gambar untuk data eksternal.

Data test eksternal hanya berisi enam gambar (empat rambu yang dikenal dan dua objek tak dikenal), sehingga metriknya bersifat ilustratif dan bukan tolok ukur yang kuat secara statistik. File kalibrasi OOD tersedia untuk kedua model MobileNetV2, tetapi belum ada file JSON evaluasi OOD MobileNetV2 terpisah di repositori.

## 7. Rekonsiliasi Artefak

Evaluasi ulang aktual dari keempat file `.keras` yang tersimpan pada `dataset/processed/test.csv` menghasilkan:

```text
Custom CNN Original   : 99.899497%
Custom CNN Augmented  : 99.798995%
MobileNetV2 Original  : 97.286432%
MobileNetV2 Augmented : 97.386934%
```

Nilai-nilai ini juga cocok dengan output notebook pelatihan di `notebooks/src/03_custom_cnn.ipynb` dan `notebooks/src/04_mobilenetv2.ipynb`.

Sumber runtime disinkronkan dengan nilai aktual tersebut:

- `results/model_evaluation.csv`
- `notebooks/backend/app/model_registry.py`
- `notebooks/frontend/src/data/evaluation.ts`
- `README.md`

Artefak lama yang masih berisi nilai lama (`99.60%`, `100.00%`, `97.59%`, `97.39%`) dan confusion matrix lama:

- `notebooks/src/05_model_evaluation.ipynb`
- `results/01_data_exploration.html`

Notebook/HTML lama tersebut dibiarkan tidak diubah untuk mempertahankan riwayat eksperimen dan tidak digunakan oleh runtime aplikasi. Laporan di masa depan harus menggunakan nilai aktual pada tabel di atas.

## 8. Keterbatasan Evaluasi

- Evaluasi menggunakan satu stratified split hold-out; tidak tersedia k-fold cross-validation atau evaluasi dengan seed berulang.
- Tugas ini hanya mencakup tiga dari 43 kelas GTSRB.
- Gambar test internal berasal dari domain GTSRB yang sama dengan data pelatihan.
- Data test eksternal sangat kecil (enam gambar), sehingga akurasi eksternal dan tingkat deteksi unknown tidak boleh dianggap sebagai benchmark yang dapat digeneralisasi.
- Metrik yang dilaporkan adalah estimasi titik; tidak ada interval kepercayaan atau uji signifikansi statistik yang disertakan.
- Evaluasi OOD hanya tersedia untuk kedua kalibrasi Custom CNN pada direktori hasil saat ini.
