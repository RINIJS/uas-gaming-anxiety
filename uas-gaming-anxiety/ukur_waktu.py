"""Mengukur waktu respons /api/predict.

Cara pakai (aplikasi harus sedang berjalan di jendela terminal lain):
    python ukur_waktu.py
Opsional: python ukur_waktu.py http://alamat-render-anda.onrender.com
Catatan: skrip ini menambah 31 baris ke riwayat. Hapus history.db sebelum merekam video demo.
"""
import json
import statistics
import sys
import time
import urllib.request

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5000").rstrip("/")
PAYLOAD = {"Age": 22, "Hours": 30, "streams": 0, "earnings": 0, "SWL1": 5, "SWL2": 5, "SWL3": 5,
           "SWL4": 4, "SWL5": 4, "Gender": "Male", "Work": "Student (college)", "Degree": "High School",
           "Platform": "PC", "Playstyle": "Multiplayer", "whyplay": "fun"}


def call():
    req = urllib.request.Request(URL + "/api/predict", data=json.dumps(PAYLOAD).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        r.read()
    return (time.perf_counter() - t) * 1000


call()  # pemanasan, tidak dihitung
times = [call() for _ in range(30)]
print(f"Alamat      : {URL}")
print(f"Jumlah uji  : {len(times)} permintaan")
print(f"Rata-rata   : {statistics.mean(times):.1f} ms")
print(f"Median      : {statistics.median(times):.1f} ms")
print(f"Tercepat    : {min(times):.1f} ms")
print(f"Terlama     : {max(times):.1f} ms")
