"""
Évalue Llama 3.2 3B, avec ou sans adaptateur QLoRA, avec exactement le même
protocole que la baseline zero-shot (même prompt, même génération, même parsing).

Modifier ADAPTER_NAME et SPLIT, puis lancer depuis le dossier our_work :
    python -m src.evaluate_qlora
"""
import os

os.environ["HF_HUB_OFFLINE"] = "1"

from unsloth import FastLanguageModel

from pathlib import Path

from src.llama_baseline import load_split, run_llama

# ---------------------------------------------------------------------------
# À modifier selon l'expérience
# ---------------------------------------------------------------------------
ADAPTER_NAME = "qlora_r16_e1"   # None = modèle de base ; sinon le nom du dossier dans outputs/ (ex. "qlora_r16_e2")
SPLIT = "test"         # "val" pour choisir le modèle, "test" une seule fois à la fin

WORK_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = WORK_DIR.parent
MAX_SEQ_LENGTH = 256


def load_model():
    """Charge le modèle de base seul, ou le modèle de base + l'adaptateur."""
    if ADAPTER_NAME is None:
        model_path = PROJECT_ROOT / "models" / "llama-3.2-3b-instruct-4bit"
    else:
        model_path = PROJECT_ROOT / "outputs" / ADAPTER_NAME / "adapter"

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(model_path),
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)  # mêmes conditions que les baselines
    return model, tokenizer


def get_result_name():
    """Choisit le nom des fichiers de résultats selon le modèle et la partie évaluée."""
    if ADAPTER_NAME is None:
        model_label = "base_zeroshot"
    else:
        model_label = ADAPTER_NAME

    if SPLIT == "test":
        if ADAPTER_NAME is None:
            return "03_llama_zeroshot_check"  # ne doit pas écraser 05_qlora
        return "05_qlora"
    return f"val_{model_label}"


if __name__ == "__main__":
    data = load_split(SPLIT)
    print(f"Évaluation de {ADAPTER_NAME or 'modèle de base'} sur {SPLIT} ({len(data)} phrases)")

    model, tokenizer = load_model()
    result_name = get_result_name()

    # Même fonction que la baseline zero-shot : pas d'exemples few-shot
    run_llama(result_name, model, tokenizer, data)      