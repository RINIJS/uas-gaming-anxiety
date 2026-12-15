import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import train_model  # noqa: E402
from app import create_app  # noqa: E402
from preprocess import TARGET_COLUMN  # noqa: E402


def synthetic_clean(n=600, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Age": r.integers(16, 45, n), "Hours": r.integers(0, 80, n), "streams": r.integers(0, 20, n),
        "earnings": r.integers(0, 2, n), "SWL_T": r.integers(5, 36, n),
        "Gender": r.choice(["Male", "Female", "Other"], n),
        "Work": r.choice(["Employed", "Unemployed", "Student (college)", "Student (school)"], n),
        "Degree": r.choice(["High School", "Bachelor", "Master", "Doctorate", "Other"], n),
        "Platform": r.choice(["PC", "Console", "Mobile", "Other"], n),
        "Playstyle": r.choice(["Multiplayer", "SinglePlayer", "Both", "Other"], n),
        "whyplay": r.choice(["fun", "relax", "improve", "win", "mixed", "other"], n),
    })
    z = 0.05 * df.Hours - 0.04 * df.Age - 0.08 * df.SWL_T + 0.8 * (df.whyplay == "relax") - 1.5 + r.normal(0, 1, n)
    df[TARGET_COLUMN] = np.where(z > 0, 12, 5)
    return df


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    train_model.fit_and_save(synthetic_clean(), out, quick=True)
    return out


@pytest.fixture
def client(artifacts, tmp_path):
    return create_app(artifacts, tmp_path / "h.db").test_client()


@pytest.fixture
def payload():
    return {"Age": 22, "Hours": 40, "streams": 2, "earnings": 0,
            "SWL1": 5, "SWL2": 5, "SWL3": 5, "SWL4": 4, "SWL5": 4, "Gender": "Male", "Work": "Employed",
            "Degree": "Bachelor", "Platform": "PC", "Playstyle": "Multiplayer", "whyplay": "relax"}
