"""
Entraînement QLoRA de Llama 3.2 3B Instruct sur Financial PhraseBank.

À lancer depuis le dossier our_work :
    python -m src.train_qlora
"""
import os

# Mode hors ligne : tout est lu depuis le disque
os.environ["HF_HUB_OFFLINE"] = "1"

from unsloth import FastLanguageModel, is_bfloat16_supported  # Unsloth en premier
from unsloth.chat_templates import train_on_responses_only

import json
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from transformers import DataCollatorForSeq2Seq
from trl import SFTConfig, SFTTrainer

from src.llama_baseline import SYSTEM_PROMPT  # exactement la même instruction que les baselines

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
WORK_DIR = Path(__file__).resolve().parents[1]          # our_work/
PROJECT_ROOT = WORK_DIR.parent
MODEL_DIR = PROJECT_ROOT / "models" / "llama-3.2-3b-instruct-4bit"
PROCESSED_DIR = WORK_DIR / "Data" / "Processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "qlora_r16_e1"     # ignoré par Git

MAX_SEQ_LENGTH = 256   # mesuré : 202 tokens au maximum
SEED = 42

# Configuration LoRA (paramètres de l'adaptateur)
LORA_R = 16
LORA_ALPHA = 16
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",   # bloc d'attention
    "gate_proj", "up_proj", "down_proj",      # bloc MLP
]

# Hyperparamètres d'entraînement
LEARNING_RATE = 2e-4
NUM_EPOCHS = 1
BATCH_SIZE = 8
GRAD_ACCUMULATION = 2   # batch effectif = 8 x 2 = 16
WARMUP_STEPS = 10       # environ 5 % des ~226 étapes
EVAL_EVERY = 25         # loss de validation toutes les 25 étapes


# ---------------------------------------------------------------------------
# 1. Chargement du modèle et ajout de LoRA
# ---------------------------------------------------------------------------
def load_model_with_lora():
    """Charge le modèle de base en 4 bits (figé), puis lui ajoute les matrices LoRA A et B."""
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(MODEL_DIR),
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",  # économise la VRAM
        random_state=SEED,
    )

    # Affiche le nombre de paramètres entraînables (attendu : ~24 M, soit ~0,75 %)
    model.print_trainable_parameters()
    return model, tokenizer


# ---------------------------------------------------------------------------
# 2. Préparation des données
# ---------------------------------------------------------------------------
def build_training_text(tokenizer, sentence, label):
    """Un exemple d'entraînement : instruction + phrase + bonne réponse, au format du chat template."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": sentence},
        {"role": "assistant", "content": label},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


def load_texts(tokenizer, split_name):
    """Charge train ou val et transforme chaque exemple en texte formaté."""
    df = pd.read_json(PROCESSED_DIR / f"{split_name}.jsonl", lines=True)
    texts = []
    for sentence, label in zip(df["sentence"], df["label"]):
        texts.append(build_training_text(tokenizer, sentence, label))
    return Dataset.from_dict({"text": texts})


# ---------------------------------------------------------------------------
# 3. Configuration de l'entraîneur
# ---------------------------------------------------------------------------
def build_trainer(model, tokenizer, train_dataset, val_dataset):
    """Configure l'entraîneur SFT et applique le masquage de la loss sur les réponses."""
    config = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        dataset_text_field="text",
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="linear",
        warmup_steps=WARMUP_STEPS,
        optim="adamw_8bit",          # optimiseur AdamW en 8 bits : moins de mémoire
        weight_decay=0.01,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        logging_steps=5,             # affiche la loss d'entraînement toutes les 5 étapes
        eval_strategy="steps",
        eval_steps=EVAL_EVERY,
        save_strategy="no",          # on sauvegarde nous-mêmes l'adaptateur à la fin
        seed=SEED,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),  # padding + labels à -100
        args=config,
    )

    # Masquage : la loss n'est calculée que sur la réponse de l'assistant
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
        response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
    )
    return trainer


def check_masking(trainer, tokenizer):
    """Vérifie qu'il ne reste dans les labels que la réponse (tout le reste vaut -100)."""
    example = trainer.train_dataset[0]
    kept_tokens = []
    for token_id in example["labels"]:
        if token_id != -100:
            kept_tokens.append(token_id)
    print("\nTokens sur lesquels la loss est calculée :", repr(tokenizer.decode(kept_tokens)))
    print(f"({len(kept_tokens)} tokens sur {len(example['labels'])})\n")


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    model, tokenizer = load_model_with_lora()

    train_dataset = load_texts(tokenizer, "train")
    val_dataset = load_texts(tokenizer, "val")
    print(f"Train : {len(train_dataset)} | Val : {len(val_dataset)}")

    trainer = build_trainer(model, tokenizer, train_dataset, val_dataset)
    check_masking(trainer, tokenizer)

    # Entraînement
    result = trainer.train()

    # Sauvegarde de l'adaptateur (matrices A et B uniquement) et du tokenizer
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUTPUT_DIR / "adapter"))
    tokenizer.save_pretrained(str(OUTPUT_DIR / "adapter"))

    # Sauvegarde de l'historique des losses (pour tracer les courbes)
    with open(OUTPUT_DIR / "log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    peak_vram_gb = torch.cuda.max_memory_allocated() / 1024**3
    print(f"\nDurée d'entraînement : {result.metrics['train_runtime'] / 60:.1f} min")
    print(f"VRAM maximale : {peak_vram_gb:.2f} Go")
    print(f"Adaptateur sauvegardé dans : {OUTPUT_DIR / 'adapter'}")