from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.testing_importing_data import load_phrasebank

# ---------------------------------------------------------------------------
# Chemins et paramètres
# ---------------------------------------------------------------------------
WORK_DIR = Path(__file__).resolve().parents[1]  # dossier our_work/
RAW_FILE = WORK_DIR / "Data" / "Sentences_AllAgree.txt"
PROCESSED_DIR = WORK_DIR / "Data" / "Processed"

RANDOM_STATE = 42  # graine fixe : le découpage sera identique à chaque exécution


# ---------------------------------------------------------------------------
# 1. Chargement et nettoyage
# ---------------------------------------------------------------------------
def prepare_data(file_path: Path) -> pd.DataFrame:
    """Charge les données brutes et retire les lignes problématiques."""
    df = load_phrasebank(file_path).to_pandas()
    n_initial = len(df)

    # Lignes vides (protection, normalement aucune)
    df = df.dropna()

    # Phrases présentes avec plusieurs labels différents (contradictions)
    labels_per_sentence = df.groupby("sentence")["label"].nunique()
    conflicts = labels_per_sentence[labels_per_sentence > 1].index
    if len(conflicts) > 0:
        print(f"Attention : {len(conflicts)} phrase(s) avec des labels contradictoires :")
        for sentence in conflicts:
            labels = df.loc[df["sentence"] == sentence, "label"].tolist()
            print(f"  - {sentence}  ->  {labels}")
        # Impossible de savoir quel label est le bon : on les retire
        df = df[~df["sentence"].isin(conflicts)]

    # Doublons : on garde une seule occurrence de chaque phrase
    df = df.drop_duplicates(subset=["sentence"]).reset_index(drop=True)

    print(f"Lignes initiales : {n_initial}")
    print(f"Lignes après nettoyage : {len(df)} ({n_initial - len(df)} supprimées)")
    return df


# ---------------------------------------------------------------------------
# 2. Découpage stratifié en trois parties
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame, random_state: int = RANDOM_STATE):
    """Découpe en train (80 %), validation (10 %) et test (10 %)."""
    # 1er découpage : 80 % train / 20 % reste
    train_df, temp_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["label"],
        random_state=random_state,
    )
    # 2e découpage : le reste en deux moitiés -> 10 % validation / 10 % test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["label"],
        random_state=random_state,
    )
    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


# ---------------------------------------------------------------------------
# 3. Vérifications
# ---------------------------------------------------------------------------
def verify_splits(splits: dict, n_total: int) -> None:
    """Affiche tailles et répartitions, et vérifie l'absence de fuite entre parties."""
    print("\nTaille et répartition des classes (%) :")
    for name, part in splits.items():
        distribution = (part["label"].value_counts(normalize=True) * 100).round(1)
        print(f"  {name:<5} : {len(part):>5} exemples | {distribution.to_dict()}")

    # Aucun exemple perdu ni dupliqué par le découpage
    assert sum(len(p) for p in splits.values()) == n_total, "La somme des parties ne correspond pas au total"

    # Aucune phrase commune entre deux parties (pas de fuite de données)
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            common = set(splits[a]["sentence"]) & set(splits[b]["sentence"])
            assert not common, f"{len(common)} phrase(s) communes entre {a} et {b}"
    print("Vérifications OK : aucune phrase commune entre les parties.")


# ---------------------------------------------------------------------------
# 4. Sauvegarde
# ---------------------------------------------------------------------------
def save_splits(splits: dict, output_dir: Path) -> None:
    """Sauvegarde chaque partie en JSONL (une ligne JSON par exemple)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        path = output_dir / f"{name}.jsonl"
        part.to_json(path, orient="records", lines=True, force_ascii=False)
        print(f"Sauvegardé : {path}")


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    data = prepare_data(RAW_FILE)
    splits = split_data(data)
    verify_splits(splits, n_total=len(data))
    save_splits(splits, PROCESSED_DIR)