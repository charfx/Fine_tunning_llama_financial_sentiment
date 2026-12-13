"""
Baselines Llama (sans entraînement) :
  03 - zero-shot : instruction + phrase
  04 - few-shot  : instruction + 6 exemples résolus + phrase

À lancer depuis le dossier our_work :
    python -m src.llama_baselines
"""
import os

# Mode hors ligne : tout est lu depuis le disque, aucune connexion à Hugging Face
os.environ["HF_HUB_OFFLINE"] = "1"

from unsloth import FastLanguageModel  # importer Unsloth avant tout le reste

import json
from pathlib import Path

import pandas as pd

from src.evaluation import LABELS, RESULTS_DIR, compute_metrics, print_metrics, save_results

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
WORK_DIR = Path(__file__).resolve().parents[1]          # our_work/
PROJECT_ROOT = WORK_DIR.parent                           # racine du projet
MODEL_DIR = PROJECT_ROOT / "models" / "llama-3.2-3b-instruct-4bit"
PROCESSED_DIR = WORK_DIR / "Data" / "Processed"

MAX_SEQ_LENGTH = 1024  
MAX_NEW_TOKENS = 5        # on attend un seul mot
N_EXAMPLES_PER_CLASS = 2  # few-shot : 2 exemples par classe = 6 au total
RANDOM_STATE = 42
N_LIMIT = None            # mettre par exemple 10 pour un test rapide

SYSTEM_PROMPT = (
    "Classify the sentiment of the following financial news sentence "
    "from an investor's point of view. "
    "Answer with exactly one word: positive, negative, or neutral."
)


# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------
def load_split(name):
    """Charge train, val ou test depuis les fichiers JSONL."""
    return pd.read_json(PROCESSED_DIR / f"{name}.jsonl", lines=True)


def load_model():
    """Charge le modèle 4 bits et son tokenizer depuis le dossier local."""
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(MODEL_DIR),
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)  # mode inférence : plus rapide, pas d'entraînement
    return model, tokenizer


# ---------------------------------------------------------------------------
# Construction des prompts
# ---------------------------------------------------------------------------
def build_zeroshot_messages(sentence):
    """Zero-shot : instruction + phrase. Pas de réponse : c'est au modèle de répondre."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": sentence},
    ]


def build_fewshot_messages(sentence, examples):
    """Few-shot : instruction + exemples résolus (faux échanges) + phrase."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example_sentence, example_label in examples:
        messages.append({"role": "user", "content": example_sentence})
        messages.append({"role": "assistant", "content": example_label})
    messages.append({"role": "user", "content": sentence})
    return messages


def select_fewshot_examples(train):
    """Choisit une fois pour toutes 2 exemples par classe dans le train, puis les mélange."""
    selected = []
    for label in LABELS:
        rows = train[train["label"] == label].sample(
            n=N_EXAMPLES_PER_CLASS, random_state=RANDOM_STATE
        )
        selected.append(rows)
    # Mélange avec une graine fixe, pour que les labels ne soient pas rangés par classe
    selected = pd.concat(selected).sample(frac=1, random_state=RANDOM_STATE)

    examples = []
    for sentence, label in zip(selected["sentence"], selected["label"]):
        examples.append((sentence, label))
    return examples


# ---------------------------------------------------------------------------
# Génération et extraction du label
# ---------------------------------------------------------------------------
def generate_answer(model, tokenizer, messages):
    """Applique le chat template, génère la réponse et renvoie uniquement le texte généré."""
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,  # termine par l'en-tête de l'assistant : au modèle de répondre
        return_tensors="pt",
        return_dict=True,
    ).to("cuda")

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,  # génération déterministe : toujours le token le plus probable
        pad_token_id=pad_id,
    )

    # outputs contient le prompt + la réponse : on garde seulement les nouveaux tokens
    prompt_length = inputs["input_ids"].shape[1]
    new_tokens = outputs[0][prompt_length:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def parse_strict(answer):
    """Strict : la réponse doit être exactement un des trois labels."""
    cleaned = answer.strip().lower().rstrip(".")
    if cleaned in LABELS:
        return cleaned
    return "invalid"


def parse_lenient(answer):
    """Souple : on cherche un (et un seul) des trois labels dans la réponse."""
    text = answer.lower()
    found = []
    for label in LABELS:
        if label in text:
            found.append(label)
    if len(found) == 1:
        return found[0]
    return "invalid"  # aucun label, ou plusieurs : ambigu


# ---------------------------------------------------------------------------
# Évaluation d'un mode (zero-shot ou few-shot)
# ---------------------------------------------------------------------------
def run_llama(name, model, tokenizer, test, examples=None):
    """Prédit sur tout le test, puis évalue et sauvegarde."""
    raw_outputs = []
    strict_preds = []
    lenient_preds = []

    total = len(test)
    for i, sentence in enumerate(test["sentence"]):
        if examples is None:
            messages = build_zeroshot_messages(sentence)
        else:
            messages = build_fewshot_messages(sentence, examples)

        answer = generate_answer(model, tokenizer, messages)
        raw_outputs.append(answer)
        strict_preds.append(parse_strict(answer))
        lenient_preds.append(parse_lenient(answer))

        if (i + 1) % 25 == 0 or (i + 1) == total:
            print(f"[{name}] {i + 1}/{total}")

    y_true = test["label"].tolist()

    # Métriques principales : parsing souple (mesure la compréhension)
    metrics = compute_metrics(y_true, lenient_preds)

    # Métriques en parsing strict (mesure aussi le respect du format)
    strict_metrics = compute_metrics(y_true, strict_preds)
    metrics["strict"] = {
        "accuracy": strict_metrics["accuracy"],
        "macro_f1": strict_metrics["macro_f1"],
    }

    # Taux de réponses valides
    metrics["valid_rate_strict"] = round(1 - strict_preds.count("invalid") / total, 4)
    metrics["valid_rate_lenient"] = round(1 - lenient_preds.count("invalid") / total, 4)

    print_metrics(name, metrics)
    print(f"Macro-F1 strict   : {metrics['strict']['macro_f1']}")
    print(f"Réponses valides  : strict {metrics['valid_rate_strict']} | souple {metrics['valid_rate_lenient']}")

    save_results(name, test["sentence"], y_true, lenient_preds, metrics, raw_outputs)


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    train = load_split("train")
    test = load_split("test")
    if N_LIMIT is not None:
        test = test.head(N_LIMIT)
    print(f"Phrases de test évaluées : {len(test)}")

    model, tokenizer = load_model()

    # 03 - Zero-shot
    run_llama("03_llama_zeroshot", model, tokenizer, test)

    # 04 - Few-shot : exemples choisis une seule fois, puis sauvegardés pour la traçabilité
    examples = select_fewshot_examples(train)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "04_fewshot_examples.json", "w") as f:
        json.dump(examples, f, indent=2)
    run_llama("04_llama_fewshot", model, tokenizer, test, examples)