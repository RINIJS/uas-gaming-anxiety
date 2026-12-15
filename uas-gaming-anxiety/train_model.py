"""Training + evaluasi model risiko kecemasan (GAD-7 >= 10).

Pemakaian:
    python train_model.py                 # unduh dataset via kagglehub
    python train_model.py --csv data.csv  # pakai file CSV lokal
Hasil disimpan di folder artifacts/.
"""
import argparse
import glob
import json
import os
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocess import (CAT_FEATURES, FEATURES, NUM_FEATURES, RISK_CUTOFF,
                        TARGET_COLUMN, clean_dataframe)

SEED = 42


def load_raw(csv_path=None):
    if csv_path is None:
        import kagglehub
        folder = kagglehub.dataset_download("divyansh22/online-gaming-anxiety-data")
        csv_path = glob.glob(os.path.join(folder, "*.csv"))[0]
    return pd.read_csv(csv_path, encoding="ISO-8859-1")


def build_pipeline(clf):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    return Pipeline([("pre", pre), ("clf", clf)])


def candidates(quick):
    if quick:
        return {
            "LogisticRegression": (LogisticRegression(max_iter=2000, class_weight="balanced"), {"clf__C": [1]}),
            "RandomForest": (RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
                             {"clf__n_estimators": [50], "clf__max_depth": [4]}),
        }
    return {
        "LogisticRegression": (LogisticRegression(max_iter=2000, class_weight="balanced"),
                               {"clf__C": [0.05, 0.1, 0.5, 1, 5]}),
        "RandomForest": (RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
                         {"clf__n_estimators": [200], "clf__max_depth": [6, 10],
                          "clf__min_samples_leaf": [5, 15]}),
        "GradientBoosting": (GradientBoostingClassifier(random_state=SEED),
                             {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05],
                              "clf__max_depth": [2, 3]}),
    }


def fit_and_save(df, out_dir="artifacts", quick=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    X = df[FEATURES]
    y = (df[TARGET_COLUMN] >= RISK_CUTOFF).astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # 1) bandingkan beberapa model dengan GridSearchCV (metrik: ROC-AUC)
    results, best_name, best_est, best_score = {}, None, None, -1
    for name, (clf, grid) in candidates(quick).items():
        gs = GridSearchCV(build_pipeline(clf), grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        gs.fit(X_tr, y_tr)
        results[name] = {"cv_roc_auc": round(gs.best_score_, 4),
                         "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}}
        print(f"{name:20s} CV ROC-AUC = {gs.best_score_:.4f}  {gs.best_params_}")
        if gs.best_score_ > best_score:
            best_name, best_est, best_score = name, gs.best_estimator_, gs.best_score_

    # 2) pilih ambang keputusan dari prediksi out-of-fold (maks. F1 kelas berisiko)
    oof = cross_val_predict(best_est, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    grid = np.arange(0.10, 0.90, 0.01)
    threshold = float(grid[int(np.argmax([f1_score(y_tr, oof >= t) for t in grid]))])

    # 3) evaluasi sekali pada data uji + pembanding baseline
    proba = best_est.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)
    base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    cm = confusion_matrix(y_te, pred)
    test = {
        "accuracy": round(accuracy_score(y_te, pred), 4),
        "precision": round(precision_score(y_te, pred, zero_division=0), 4),
        "recall": round(recall_score(y_te, pred), 4),
        "f1": round(f1_score(y_te, pred), 4),
        "roc_auc": round(roc_auc_score(y_te, proba), 4),
        "confusion_matrix": cm.tolist(),
    }
    baseline = {"accuracy": round(accuracy_score(y_te, base.predict(X_te)), 4)}
    print("Model terpilih:", best_name, "| threshold:", round(threshold, 2))
    print("Test:", test, "| baseline:", baseline)

    # 4) pentingnya fitur (permutation importance, per fitur asli)
    pi = permutation_importance(best_est, X_te, y_te, scoring="roc_auc", n_repeats=10,
                                random_state=SEED, n_jobs=-1)
    importance = sorted(
        [{"feature": f, "importance": round(float(max(m, 0)), 5)} for f, m in zip(FEATURES, pi.importances_mean)],
        key=lambda d: d["importance"], reverse=True)

    # 5) simpan artefak
    meta = {
        "threshold": round(threshold, 3),
        "risk_cutoff": RISK_CUTOFF,
        "choices": {c: sorted(df[c].unique().tolist()) for c in CAT_FEATURES},
        "ranges": {"Age": [int(df.Age.min()), int(df.Age.max())], "Hours": [0, 119], "streams": [0, 119], "SWL_T": [5, 35]},
        "defaults": {"Age": int(df.Age.median()), "Hours": int(df.Hours.median()), "streams": 0},
    }
    metrics = {
        "model": best_name, "sklearn_version": sklearn.__version__,
        "n_rows": int(len(df)), "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "positive_rate": round(float(y.mean()), 4), "candidates": results,
        "threshold": meta["threshold"], "test": test, "baseline": baseline,
        "feature_importance": importance,
    }
    joblib.dump(best_est, out / "model.joblib")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center")
    ax.set_xticks([0, 1], ["Tidak berisiko", "Berisiko"], fontsize=8)
    ax.set_yticks([0, 1], ["Tidak berisiko", "Berisiko"], fontsize=8)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title("Confusion matrix (data uji)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.2))
    top = importance[::-1]
    ax.barh([d["feature"] for d in top], [d["importance"] for d in top], color="#1E5C63")
    ax.set_xlabel("Penurunan ROC-AUC saat fitur diacak"); ax.set_title("Pentingnya fitur", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=150); plt.close(fig)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="path CSV lokal (default: unduh dari Kaggle)")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--quick", action="store_true", help="grid kecil, untuk uji cepat")
    a = ap.parse_args()
    df = clean_dataframe(load_raw(a.csv))
    print("Baris setelah pembersihan:", len(df), "| proporsi berisiko:",
          round(float((df[TARGET_COLUMN] >= RISK_CUTOFF).mean()), 3))
    fit_and_save(df, a.out, a.quick)


if __name__ == "__main__":
    main()
