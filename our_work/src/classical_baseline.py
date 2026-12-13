"""
Baselines classiques :
  01 - classe majoritaire
  02 - TF-IDF + régression logistique

À lancer depuis le dossier our_work :
    python -m src.classical_baselines
"""
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from src.evaluation import compute_metrics, print_metrics, save_results

WORK_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = WORK_DIR / "Data" / "Processed"


def load_split(name):
    """Charge train, val ou test depuis les fichiers JSONL."""
    return pd.read_json(PROCESSED_DIR / f"{name}.jsonl", lines=True)


def run_majority(train, test):
    """Baseline 01 : prédit toujours la classe la plus fréquente du train."""
    model = DummyClassifier(strategy="most_frequent")
    model.fit(train["sentence"], train["label"])  # apprend seulement : "neutral" est la plus fréquente
    y_pred = model.predict(test["sentence"])

    metrics = compute_metrics(test["label"], y_pred)
    print_metrics("01_majority", metrics)
    save_results("01_majority", test["sentence"], test["label"], y_pred, metrics)


def build_tfidf_logreg(c_value):
    """Construit le pipeline TF-IDF -> régression logistique."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),  # mots seuls + paires de mots
        ("logreg", LogisticRegression(
            C=c_value,
            class_weight="balanced",  # compense le déséquilibre des classes
            max_iter=1000,
        )),
    ])


def run_tfidf_logreg(train, val, test):
    """Baseline 02 : TF-IDF + régression logistique, C choisi sur la validation."""
    # 1. Choisir C sur la validation (jamais sur le test)
    best_c = None
    best_val_f1 = -1
    for c_value in [0.1, 1, 10, 100]:
        model = build_tfidf_logreg(c_value)
        model.fit(train["sentence"], train["label"])
        val_pred = model.predict(val["sentence"])
        val_f1 = f1_score(val["label"], val_pred, average="macro")
        print(f"C = {c_value:<5} -> macro-F1 validation = {val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_value
    print(f"Meilleur C : {best_c}")

    # 2. Entraîner avec le meilleur C, puis évaluer une seule fois sur le test
    model = build_tfidf_logreg(best_c)
    model.fit(train["sentence"], train["label"])
    y_pred = model.predict(test["sentence"])

    metrics = compute_metrics(test["label"], y_pred)
    metrics["best_C"] = best_c  # on garde le réglage choisi
    print_metrics("02_tfidf_logreg", metrics)
    save_results("02_tfidf_logreg", test["sentence"], test["label"], y_pred, metrics)


if __name__ == "__main__":
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    print(f"Train : {len(train)} | Val : {len(val)} | Test : {len(test)}")

    run_majority(train, test)
    run_tfidf_logreg(train, val, test)