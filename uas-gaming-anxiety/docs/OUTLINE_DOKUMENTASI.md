# Kerangka Dokumentasi Teknis (PDF + Video) dan pemetaan ke rubrik

## 1. Platform yang dipilih (rubrik 15%)
- Mengapa web + Flask: input tabular cocok dengan form, API dapat dipakai klien lain, mudah diakses dosen via URL.
- Perbandingan singkat dengan desktop, mobile, Streamlit; arsitektur (browser -> Flask -> pipeline sklearn -> SQLite).

## 2. Model dan integrasi (rubrik 25%)
- Dataset, pembersihan (`preprocess.py`), definisi target, fitur yang dibuang dan alasannya (kebocoran GADE).
- Perbandingan 3 model + baseline, GridSearchCV 5-fold, pemilihan ambang. Tampilkan tabel dari `artifacts/metrics.json`.
- Gambar: `confusion_matrix.png`, `feature_importance.png`. Bahas keterbatasan secara jujur.
- Integrasi: satu `Pipeline` disimpan `joblib`, dimuat saat startup, validasi input, `/api/predict`.
- Bukti akurasi: prediksi aplikasi untuk beberapa baris data uji sama dengan prediksi di notebook.

## 3. Antarmuka (rubrik 20%)
- Tangkapan layar form, hasil (meter + faktor), pesan error validasi, riwayat.
- Alur penggunaan; bagaimana disclaimer dan pesan hasil ditulis.

## 4. Fungsionalitas dan kinerja (rubrik 20%)
- Demo: input valid, nilai ekstrem (0 dan 119 jam), input salah, model tidak ada (503).
- Waktu respons (ukur dengan `curl -w "%{time_total}"`).

## 5. Testing dan debugging (rubrik 10%)
- Hasil `pytest` (16 test), tabel kasus uji, bug yang ditemukan dan perbaikannya (isi dari pengalaman Anda sendiri).
- Pengujian di server deploy (URL publik).

## 6. Video (maks. beberapa menit)
Urutan: tujuan -> arsitektur -> training singkat -> demo aplikasi -> pengujian -> kesimpulan.
