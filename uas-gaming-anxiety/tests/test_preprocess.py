import pandas as pd

from preprocess import FEATURES, clean_dataframe


def raw_rows():
    return pd.DataFrame({
        "Age": [21, 30, 25, 19], "Hours": [20, 150, 10, 8], "streams": [0, 0, 1, 0],
        "earnings": ["I play for fun", "I earn money", "no", "I play for fun"],
        "Gender": ["Male", "Female", "Other", "male"],
        "Work": ["Student at college / university", "Employed", None, "Unemployed / between jobs"],
        "Degree": ["Bachelor (or equivalent)", "Ph.D., Psy. D., MD (or equivalent)", None, "High school diploma (or equivalent)"],
        "Platform": ["PC", "Console (PlayStation, Xbox, ...)", "Smartphone / Tablet", "PC"],
        "Playstyle": ["Multiplayer - online with friends", "Singleplayer", "Both", "all of them"],
        "whyplay": ["having fun", "relax and win", "improve", "xyz"],
        "GAD_T": [3, 12, 8, 15], "SWL_T": [20, 25, 30, 15],
    })


def test_cleaning_filters_and_maps():
    df = clean_dataframe(raw_rows())
    assert len(df) == 2                      # baris Hours=150 (outlier) dan Work kosong dibuang
    assert list(df.columns[:len(FEATURES)]) == FEATURES or set(FEATURES) <= set(df.columns)
    assert df.Platform.tolist() == ["PC", "PC"]
    assert df.Work.tolist() == ["Student (college)", "Unemployed"]
    assert df.whyplay.tolist() == ["fun", "other"]
    assert df.earnings.tolist() == [0, 0]
