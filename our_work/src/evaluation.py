"""
Fonctions d'évaluation communes à tous les systèmes du projet.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# Ordre fixe des classes : identique pour tous les systèmes
LABELS = ["negative", "neutral", "positive"]

# Dossier des résultats : our_work/results/
WORK_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = WORK_DIR / "results"


def compute_metrics(y_true, y_pred):
    """Calcule les métriques à partir des vrais labels et des labels prédits."""
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    report = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)

    metrics = {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": {},
        "confusion_matrix": matrix.tolist(),  # tableau NumPy -> liste, pour le JSON
        "labels_order": LABELS,
    }

    # Précision, rappel et F1 pour chaque classe
    for label in LABELS:
        metrics["per_class"][label] = {
            "precision": round(report[label]["precision"], 4),
            "recall": round(report[label]["recall"], 4),
            "f1": round(report[label]["f1-score"], 4),
            "support": int(report[label]["support"]),  # nombre d'exemples de la classe
        }

    return metrics


def print_metrics(name, metrics):
    """Affiche un résumé lisible des métriques."""
    print(f"\n===== {name} =====")
    print(f"Accuracy : {metrics['accuracy']}")
    print(f"Macro-F1 : {metrics['macro_f1']}")
    for label in LABELS:
        print(f"  F1 {label:<8} : {metrics['per_class'][label]['f1']}")
    print("Matrice de confusion (lignes = vrai, colonnes = prédit) :")
    print(f"  ordre : {LABELS}")
    for row in metrics["confusion_matrix"]:
        print(f"  {row}")


def save_results(name, sentences, y_true, y_pred, metrics, raw_outputs=None):
    """Sauvegarde les métriques (JSON) et les prédictions (CSV) dans results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Les métriques
    metrics_path = RESULTS_DIR / f"{name}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # 2. Les prédictions, une ligne par phrase du test
    predictions = pd.DataFrame(
        {"sentence": sentences, "y_true": y_true, "y_pred": y_pred}
    )
    if raw_outputs is not None:
        predictions["raw_output"] = raw_outputs  # réponse brute du LLM
    predictions_path = RESULTS_DIR / f"{name}_predictions.csv"
    predictions.to_csv(predictions_path, index=False)

    print(f"Sauvegardé : {metrics_path}")
    print(f"Sauvegardé : {predictions_path}")