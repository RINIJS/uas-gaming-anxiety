"""Pembersihan data mentah dataset Online Gaming Anxiety.

Dipakai bersama oleh train_model.py (data mentah Kaggle) dan app.py
(daftar fitur/kolom), supaya training dan deployment memakai definisi yang sama.
"""
import pandas as pd

NUM_FEATURES = ["Age", "Hours", "streams", "earnings", "SWL_T"]  # SWL_T = jumlah 5 item SWLS (5-35)
CAT_FEATURES = ["Gender", "Work", "Degree", "Platform", "Playstyle", "whyplay"]
FEATURES = NUM_FEATURES + CAT_FEATURES

TARGET_COLUMN = "GAD_T"   # skor GAD-7 (0-21)
RISK_CUTOFF = 10          # >= 10 : kecemasan sedang-berat (batas yang sama dengan notebook UTS)
MAX_HOURS = 120           # outlier dibuang, sama seperti notebook UTS


def _t(x):
    return x.lower() if isinstance(x, str) else ""


def clean_platform(x):
    t = _t(x)
    if "console" in t or "playstation" in t or "xbox" in t:
        return "Console"
    if "pc" in t:
        return "PC"
    if "smartphone" in t or "tablet" in t or "mobile" in t:
        return "Mobile"
    return "Other"


def clean_gender(x):
    t = _t(x).strip()
    if t == "male":
        return "Male"
    if t == "female":
        return "Female"
    return "Other"


def clean_work(x):
    t = _t(x)
    if "unemployed" in t:
        return "Unemployed"
    if "employed" in t:
        return "Employed"
    if "college" in t or "university" in t:
        return "Student (college)"
    if "school" in t:
        return "Student (school)"
    return None


def clean_degree(x):
    t = _t(x)
    if any(k in t for k in ["ph.d", "psy. d", "psy.d", "md"]):
        return "Doctorate"
    if "master" in t:
        return "Master"
    if "bachelor" in t:
        return "Bachelor"
    if "high school" in t:
        return "High School"
    return "Other"


def clean_playstyle(x):
    t = _t(x)
    multi = any(k in t for k in ["multiplayer", "online", "friend", "stranger", "internet", "match"])
    single = any(k in t for k in ["single", "alone", "solo"])
    if (multi and single) or any(k in t for k in ["both", "everything", "mix", "all of", "all the"]):
        return "Both"
    if multi:
        return "Multiplayer"
    if single:
        return "SinglePlayer"
    return "Other"


_MOTIVES = {
    "fun": ["fun", "enjoy", "entertain", "bored", "socializ", "friend"],
    "relax": ["relax", "stress", "forget", "depress", "distract", "escap", "problem", "wast"],
    "improve": ["improv", "better", "skill", "goal"],
    "win": ["win", "compet", "loot"],
}


def clean_whyplay(x):
    t = _t(x)
    hits = [m for m, kws in _MOTIVES.items() if any(k in t for k in kws)]
    if len(hits) == 1:
        return hits[0]
    if len(hits) >= 2 or any(k in t for k in ["all of", "everything", "any"]):
        return "mixed"
    return "other"


def clean_earnings(x):
    t = _t(x)
    keys = ["earn", "money", "both", "pay", "paid", "living", "$", "career", "job", "tourn"]
    return 1 if any(k in t for k in keys) else 0


def clean_dataframe(raw: pd.DataFrame) -> pd.DataFrame:
    """Ubah data mentah Kaggle menjadi tabel bersih: FEATURES + GAD_T."""
    df = pd.DataFrame(index=raw.index)
    for col in ["Age", "Hours", "streams", "SWL_T", TARGET_COLUMN]:
        df[col] = pd.to_numeric(raw[col], errors="coerce")
    df["earnings"] = raw["earnings"].map(clean_earnings)
    df["Gender"] = raw["Gender"].map(clean_gender)
    df["Work"] = raw["Work"].map(clean_work)
    df["Degree"] = raw["Degree"].map(clean_degree)
    df["Platform"] = raw["Platform"].map(clean_platform)
    df["Playstyle"] = raw["Playstyle"].map(clean_playstyle)
    df["whyplay"] = raw["whyplay"].map(clean_whyplay)

    df = df.dropna(subset=["Age", "Hours", "streams", "SWL_T", "Work", TARGET_COLUMN])
    df = df[(df.Hours >= 0) & (df.Hours < MAX_HOURS) & (df.streams >= 0) & (df.streams < MAX_HOURS)]
    df = df[(df.Age >= 10) & (df.Age <= 80) & (df.SWL_T >= 5) & (df.SWL_T <= 35)]
    return df.reset_index(drop=True)
