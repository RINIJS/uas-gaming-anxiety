# Skrining Risiko Kecemasan Pemain Game (UAS Machine Learning)

Aplikasi web Flask yang memprediksi apakah pola bermain seseorang mirip dengan pemain yang melaporkan
kecemasan sedang-berat (GAD-7 >= 10). Dataset: Online Gaming Anxiety (Kaggle, `divyansh22/online-gaming-anxiety-data`).

> Alat skrining edukatif, bukan diagnosis medis.

## Struktur
| File | Fungsi |
|---|---|
| `preprocess.py` | Pembersihan data mentah, daftar fitur, definisi target |
| `train_model.py` | Perbandingan model, tuning, pemilihan ambang, evaluasi, simpan `artifacts/` |
| `app.py` | Flask: `/`, `/api/predict`, `/api/history`, `/health` (validasi + SQLite riwayat) |
| `templates/index.html` | Antarmuka (form, meter risiko, faktor, riwayat) |
| `tests/` | 16 test otomatis (pytest) |
| `artifacts/` | `model.joblib`, `meta.json`, `metrics.json`, gambar evaluasi (dibuat oleh training) |

## Menjalankan lokal
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train_model.py            # unduh dataset via kagglehub, latih, simpan ke artifacts/
# atau: python train_model.py --csv path/ke/file.csv
python -m pytest -q              # opsional: jalankan test
python app.py                    # buka http://127.0.0.1:5000
```
Latih model di lingkungan yang sama dengan yang menjalankan aplikasi (versi scikit-learn harus sama).
Jika dilatih di Colab, jalankan `pip install -r requirements.txt` yang sama di sana, atau latih di laptop.

## API
```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d '{
 "Age":22,"Hours":40,"streams":2,"earnings":0,"Gender":"Male","Work":"Employed",
 "Degree":"Bachelor","Platform":"PC","Playstyle":"Multiplayer","whyplay":"relax"}'
```
Respons: `probability`, `threshold`, `band` (rendah/waspada/tinggi), `at_risk`, `message`, `factors`.
Input tidak valid menghasilkan HTTP 400 dengan pesan per kolom; model belum dilatih menghasilkan HTTP 503.

## Deploy (Render, gratis)
1. Pastikan `artifacts/` ikut di-commit ke GitHub (hasil training).
2. Render > New Web Service > pilih repo. Build: `pip install -r requirements.txt`. Start: `gunicorn app:app`.
3. Salin URL publik ke dokumentasi. Catatan: riwayat SQLite hilang saat service restart di paket gratis.

## Catatan desain model
- Target biner dari `GAD_T >= 10`. Fitur hanya kebiasaan/profil, tanpa kuesioner klinis.
- `GADE`, `SWL`, `SPIN` sengaja tidak dipakai: `GADE` hampir identik dengan target (kebocoran), sedangkan SWL/SPIN
  tidak bisa diminta dari pengguna biasa.
- Ambang keputusan dipilih dari prediksi out-of-fold di data latih (maks. F1), lalu diuji sekali di data uji.
- Laporkan hasil apa adanya: prediksi kecemasan dari kebiasaan bermain saja cenderung berkinerja sedang.

## Hasil training pada dataset asli (13.295 baris, 17,4% kelas berisiko)
Fitur: usia, jam bermain, jam streaming, penghasilan, jenis kelamin, pekerjaan, pendidikan, platform, gaya bermain,
alasan bermain, dan skor kepuasan hidup SWL (5 pertanyaan skala 1-7, dijumlahkan menjadi `SWL_T` 5-35).

| Model | CV ROC-AUC |
|---|---|
| Gradient Boosting (terpilih) | 0.754 |
| Logistic Regression | 0.753 |
| Random Forest | 0.750 |

Data uji: ROC-AUC 0.726, recall kelas berisiko 0.571, precision 0.347, F1 0.432 (ambang 0.21).
Akurasi 0.739 lebih rendah dari baseline "selalu tidak berisiko" (0.826), jadi akurasi bukan metrik yang tepat
untuk data tidak seimbang ini; ambang sengaja diturunkan agar lebih banyak kasus berisiko tertangkap (recall).
Pembanding: tanpa SWL (perilaku saja) ROC-AUC hanya sekitar 0.61-0.63. Faktor terpenting hasil permutation
importance adalah SWL_T, jauh di atas yang lain. Jenis kelamin berada di urutan kedua, kemungkinan efek ketidakseimbangan
data (94% laki-laki, 98% PC, usia median 20), sehingga hasil tidak berlaku umum.
