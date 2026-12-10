from pathlib import Path

from datasets import Dataset

# Racine du projet = le dossier parent de our_work/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "Data" / "Sentences_AllAgree.txt"


def load_phrasebank(txt_path: Path = DATA_FILE) -> Dataset:
    """Charge Financial PhraseBank (100 % d'accord) en Dataset Hugging Face."""
    sentences, labels = [], []
    with open(txt_path, encoding="iso-8859-1") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sentence, label = line.rsplit("@", 1)
            sentences.append(sentence.strip())
            labels.append(label.strip())
    return Dataset.from_dict({"sentence": sentences, "label": labels})


if __name__ == "__main__":
    ds = load_phrasebank()
    print(ds)
    print(ds[0])