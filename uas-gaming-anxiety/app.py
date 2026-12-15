"""Aplikasi web Flask: skrining risiko kecemasan pemain game (model scikit-learn)."""
import json
import math
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from preprocess import CAT_FEATURES, FEATURES, NUM_FEATURES

BASE = Path(__file__).parent

LABELS = {
    "Gender": {"Male": "Laki-laki", "Female": "Perempuan", "Other": "Lainnya"},
    "Work": {"Employed": "Bekerja", "Unemployed": "Tidak bekerja / mencari kerja",
             "Student (college)": "Mahasiswa", "Student (school)": "Pelajar sekolah"},
    "Degree": {"High School": "SMA / sederajat", "Bachelor": "Sarjana (S1)", "Master": "Magister (S2)",
               "Doctorate": "Doktor / profesional (S3, MD)", "Other": "Lainnya"},
    "Platform": {"PC": "PC", "Console": "Konsol (PlayStation, Xbox, ...)", "Mobile": "Ponsel / tablet",
                 "Other": "Lainnya"},
    "Playstyle": {"Multiplayer": "Multiplayer / online", "SinglePlayer": "Single player",
                  "Both": "Keduanya", "Other": "Lainnya"},
    "whyplay": {"fun": "Bersenang-senang", "relax": "Relaksasi / melepas stres",
                "improve": "Meningkatkan kemampuan", "win": "Menang / berkompetisi",
                "mixed": "Beberapa alasan sekaligus", "other": "Lainnya"},
}
SWL_KEYS = ["SWL1", "SWL2", "SWL3", "SWL4", "SWL5"]
SWL_ITEMS = [
    "Dalam banyak hal, hidup saya mendekati ideal saya.",
    "Kondisi hidup saya sangat baik.",
    "Saya puas dengan hidup saya.",
    "Sejauh ini saya mendapatkan hal-hal penting yang saya inginkan dalam hidup.",
    "Jika saya bisa mengulang hidup, saya hampir tidak akan mengubah apa pun.",
]
SWL_SCALE = ["Sangat tidak setuju", "Tidak setuju", "Agak tidak setuju", "Netral",
             "Agak setuju", "Setuju", "Sangat setuju"]
FEATURE_NAMES = {
    "SWL_T": "Kepuasan hidup (SWL)",
    "Age": "Usia", "Hours": "Jam bermain per minggu", "streams": "Jam streaming per minggu",
    "earnings": "Penghasilan dari game", "Gender": "Jenis kelamin", "Work": "Status pekerjaan",
    "Degree": "Pendidikan", "Platform": "Platform", "Playstyle": "Gaya bermain", "whyplay": "Alasan bermain",
}


def load_artifacts(folder):
    folder = Path(folder)
    try:
        model = joblib.load(folder / "model.joblib")
        meta = json.loads((folder / "meta.json").read_text())
        metrics = json.loads((folder / "metrics.json").read_text())
        return model, meta, metrics
    except FileNotFoundError:
        return None, None, None


def validate(payload, meta):
    """Kembalikan (data_bersih, errors). errors berisi pesan per kolom."""
    if not isinstance(payload, dict):
        return None, {"_": "Body harus berupa objek JSON."}
    clean, errors = {}, {}
    for col in NUM_FEATURES:
        if col == "SWL_T":
            continue
        raw = payload.get(col)
        if raw is None or raw == "":
            errors[col] = "Wajib diisi."
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            errors[col] = "Harus berupa angka."
            continue
        if math.isnan(v) or math.isinf(v):
            errors[col] = "Harus berupa angka."
        elif col == "earnings":
            if v not in (0.0, 1.0):
                errors[col] = "Harus 0 atau 1."
            else:
                clean[col] = int(v)
        else:
            lo, hi = meta["ranges"][col]
            if not lo <= v <= hi:
                errors[col] = f"Harus antara {lo} dan {hi}."
            else:
                clean[col] = v
    swl = []
    for k in SWL_KEYS:
        raw = payload.get(k)
        try:
            v = float(raw)
        except (TypeError, ValueError):
            errors[k] = "Wajib dipilih."
            continue
        if v != int(v) or not 1 <= v <= 7:
            errors[k] = "Harus 1 sampai 7."
        else:
            swl.append(int(v))
    if len(swl) == len(SWL_KEYS):
        clean["SWL_T"] = sum(swl)
    for col in CAT_FEATURES:
        v = payload.get(col)
        if v is None or v == "":
            errors[col] = "Wajib dipilih."
        elif v not in meta["choices"][col]:
            errors[col] = "Pilihan tidak dikenal."
        else:
            clean[col] = v
    return (None, errors) if errors else (clean, {})


def risk_band(p, threshold):
    if p >= threshold:
        return "tinggi"
    return "waspada" if p >= threshold * 0.6 else "rendah"


MESSAGES = {
    "rendah": "Pola Anda mirip pemain dengan skor kecemasan rendah.",
    "waspada": "Pola Anda mendekati kelompok berisiko. Perhatikan jam bermain dan istirahat.",
    "tinggi": "Pola Anda mirip pemain dengan kecemasan sedang-berat. Pertimbangkan berbicara dengan tenaga profesional.",
}


def create_app(artifact_dir=None, db_path=None):
    app = Flask(__name__)
    artifact_dir = artifact_dir or os.environ.get("ARTIFACT_DIR", BASE / "artifacts")
    db_path = str(db_path or os.environ.get("DB_PATH", BASE / "history.db"))
    model, meta, metrics = load_artifacts(artifact_dir)

    def db():
        con = sqlite3.connect(db_path)
        con.row_factory = sqlite3.Row
        return con

    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, inputs TEXT,
            probability REAL, band TEXT)""")

    @app.get("/")
    def index():
        if meta is None:
            return render_template("index.html", ready=False), 503
        fields = {c: [(v, LABELS[c].get(v, v)) for v in meta["choices"][c]] for c in CAT_FEATURES}
        return render_template("index.html", ready=True, fields=fields, meta=meta,
                               model_name=metrics["model"], swl_items=list(zip(SWL_KEYS, SWL_ITEMS)), swl_scale=SWL_SCALE, auc=metrics["test"]["roc_auc"],
                               recall=metrics["test"]["recall"])

    @app.get("/health")
    def health():
        return jsonify(status="ok" if model is not None else "model_missing",
                       model=metrics["model"] if metrics else None), (200 if model is not None else 503)

    @app.post("/api/predict")
    def predict():
        if model is None:
            return jsonify(error="Model belum tersedia. Jalankan train_model.py terlebih dahulu."), 503
        data, errors = validate(request.get_json(silent=True), meta)
        if errors:
            return jsonify(error="Input tidak valid.", fields=errors), 400
        p = float(model.predict_proba(pd.DataFrame([data], columns=FEATURES))[0, 1])
        thr = meta["threshold"]
        band = risk_band(p, thr)
        with db() as con:
            con.execute("INSERT INTO predictions (created_at, inputs, probability, band) VALUES (?,?,?,?)",
                        (datetime.now().isoformat(timespec="seconds"), json.dumps(data), p, band))
        top = [d for d in metrics["feature_importance"] if d["importance"] > 0][:5]
        biggest = top[0]["importance"] if top else 1
        return jsonify(
            probability=round(p, 4), threshold=thr, band=band, at_risk=p >= thr, message=MESSAGES[band],
            factors=[{"name": FEATURE_NAMES[d["feature"]], "weight": round(d["importance"] / biggest, 3)}
                     for d in top])

    @app.get("/api/history")
    def history():
        with db() as con:
            rows = con.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 10").fetchall()
        out = []
        for r in rows:
            inp = json.loads(r["inputs"])
            out.append({"time": r["created_at"], "probability": round(r["probability"], 3), "band": r["band"],
                        "hours": inp["Hours"], "age": int(inp["Age"]), "platform": inp["Platform"]})
        return jsonify(out)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True)
