# Daftar Periksa Tangkapan Layar

Belum ada tangkapan layar yang disertakan di repositori ini. UI aplikasi sudah diimplementasikan, tetapi tangkapan layar akhir harus diambil dari aplikasi yang sedang berjalan, bukan dibuat sebagai mockup atau placeholder.

## Tangkapan Layar yang Diperlukan

| # | Nama File yang Disarankan | Halaman / Status | Yang Harus Ditampilkan |
|---:|---|---|---|
| 1 | `01-overview.png` | `/` | Halaman Overview dengan ringkasan proyek, ringkasan dataset, peringkat model, dan alur kerja |
| 2 | `02-recognition-result.png` | `/recognition-studio` | Prediksi berhasil untuk rambu lalu lintas yang dikenal, termasuk model yang dipilih, kelas, confidence, tiga probabilitas teratas, dan OOD `PASSED` |
| 3 | `03-unknown-ood.png` | `/recognition-studio` | Input tak dikenal yang ditolak, termasuk status `UNKNOWN` dan OOD `REJECTED` (atau penolakan pre-filter ImageNet dengan `model_executed=false`) |
| 4 | `04-model-analytics.png` | `/model-analytics` | Tabel evaluasi, kurva pelatihan, dan setidaknya satu confusion matrix |
| 5 | `05-dataset-explorer.png` | `/dataset-explorer` | Total dataset, distribusi split, dan jumlah per kelas |
| 6 | `06-api-docs.png` | `http://127.0.0.1:8000/docs` | Swagger UI FastAPI yang menampilkan `/api/predict`, `/api/models`, `/api/health`, dan `/api/dataset` |

## Alur Pengambilan

1. Jalankan backend dari `notebooks/backend`:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```
2. Jalankan frontend dari `notebooks/frontend`:
   ```powershell
   npm run dev
   ```
3. Buka `http://localhost:3000` dan pastikan indikator status backend online.
4. Ambil setiap halaman dengan viewport desktop yang konsisten (disarankan `1440 × 900`) tanpa UI browser dan konten desktop lain yang tidak berkaitan.
5. Untuk tangkapan layar unknown/OOD, gunakan gambar dari `external_test/unknown/`; untuk prediksi yang dikenal, gunakan gambar dari `external_test/speed_limit_30/`, `external_test/speed_limit_50/`, `external_test/yield/`, atau gambar test GTSRB.
6. Simpan file di direktori ini dengan nama file yang disarankan di atas.
7. Perbarui tabel tangkapan layar di `README.md` root agar gambar benar-benar ditampilkan.

## Aturan Kualitas

- Jangan gunakan tangkapan layar palsu, hasil edit, atau placeholder.
- Jangan menampilkan rahasia lokal, file environment, riwayat terminal, atau path pribadi.
- Pastikan semua nilai konsisten dengan hasil model yang sebenarnya (`99.90%`, `99.80%`, `97.29%`, `97.39%`).
- Utamakan format PNG; kompres gambar berukuran besar sebelum di-commit.
- Jika tangkapan layar tidak dapat diambil, biarkan status tabel sebagai `Belum disertakan` dan jangan tambahkan referensi gambar yang kosong atau rusak.
