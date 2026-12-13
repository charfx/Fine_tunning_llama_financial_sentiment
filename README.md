<div align="center">

# 📈 Fine-tuning QLoRA de Llama 3.2 3B pour l'analyse de sentiment financier

**Apprendre à un LLM à juger une news financière du point de vue d'un investisseur**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)
![Unsloth](https://img.shields.io/badge/Unsloth-QLoRA-6E40C9)
![Hugging Face](https://img.shields.io/badge/🤗%20Transformers-TRL%20%7C%20PEFT-FFD21E)
![GPU](https://img.shields.io/badge/GPU-RTX%204060%20Laptop%208%20Go-76B900?logo=nvidia&logoColor=white)
![Licence données](https://img.shields.io/badge/Données-CC%20BY--NC--SA%203.0-lightgrey)

</div>

---

## 🎯 En une phrase

En entraînant seulement **0,75 % des paramètres** de Llama 3.2 3B pendant **une epoch (~5 minutes sur un GPU de laptop)**, le **macro-F1 passe de 0,911 à 0,987** sur le jeu de test, et le nombre d'erreurs est divisé par **6** (19 → 3).

---

## 📊 Résultats

Tous les systèmes sont évalués sur **le même jeu de test** (226 phrases jamais utilisées pour entraîner ni pour régler), avec les mêmes métriques.

| # | Système | Entraînement ? | Accuracy | **Macro-F1** | F1 negative | F1 neutral | F1 positive | Erreurs |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 01 | Classe majoritaire (toujours « neutral ») | – | 0,611 | 0,253 | 0,00 | 0,76 | 0,00 | 88 |
| 02 | TF-IDF + régression logistique | ✅ (classique) | 0,925 | 0,904 | 0,88 | 0,96 | 0,87 | 17 |
| 03 | Llama 3.2 3B — zero-shot | ❌ | 0,916 | 0,911 | 0,95 | 0,93 | 0,85 | 19 |
| 04 | Llama 3.2 3B — few-shot (6 exemples) | ❌ | 0,903 | 0,889 | 0,89 | 0,93 | 0,85 | 22 |
| **05** | **Llama 3.2 3B + adaptateur QLoRA** | ✅ (LoRA) | **0,987** | **0,987** | **1,00** | **0,99** | **0,97** | **3** |

### Ce qu'il faut retenir

- ✅ **Le fine-tuning fonctionne** : entre 03 et 05, *seul l'adaptateur change* (même modèle, même prompt, même test). Le gain de **+7,6 points** vient donc de l'entraînement.
- ✅ **Il bat le meilleur prompt possible** : le few-shot (04) fait même un peu moins bien que le zero-shot. Pour cette tâche, entraîner apporte bien plus qu'un bon prompt.
- ✅ **La faiblesse du modèle de base est corrigée** : il classait 12 phrases positives en « neutral » (trop prudent). Il n'en reste que 3.
- ✅ **Plus aucune erreur grave** : aucune phrase négative n'est classée positive.
- ⚖️ **La méthode classique est très compétitive** : TF-IDF atteint déjà 0,904, car beaucoup de phrases contiennent des mots explicites (« rose », « fell », « loss »).

### Matrices de confusion (lignes = vrai label, colonnes = prédiction)

<table>
<tr><th>03 — Llama zero-shot</th><th>05 — Llama + QLoRA</th></tr>
<tr><td>

|  | neg | neu | pos |
|---|:---:|:---:|:---:|
| **neg** | 30 | 1 | 0 |
| **neu** | 2 | 132 | 4 |
| **pos** | 0 | **12** | 45 |

</td><td>

|  | neg | neu | pos |
|---|:---:|:---:|:---:|
| **neg** | 31 | 0 | 0 |
| **neu** | 0 | 138 | 0 |
| **pos** | 0 | **3** | 54 |

</td></tr>
</table>

---

## 🧭 Le projet en un coup d'œil

```mermaid
flowchart LR
    A["📄 Financial PhraseBank<br/>2 264 phrases"] --> B["🧹 Nettoyage<br/>5 doublons retirés"]
    B --> C["✂️ Split stratifié<br/>80 / 10 / 10"]
    C --> D["📏 Baselines<br/>01 → 04"]
    C --> E["🏋️ Entraînement QLoRA<br/>sur train"]
    E --> F["🔎 Choix des epochs<br/>sur val"]
    F --> G["🧪 Évaluation finale<br/>sur test (une seule fois)"]
    D --> H["📊 Tableau comparatif"]
    G --> H
```

---

## 🗂️ Les données

**[Financial PhraseBank v1.0](https://huggingface.co/datasets/takala/financial_phrasebank)** (Malo et al., 2014) : des phrases de news financières en anglais, annotées par des experts **du point de vue d'un investisseur** : la news a-t-elle un impact positif, négatif ou neutre sur le cours de l'action ?

On utilise le sous-ensemble **« 100 % d'accord »** : seules les phrases sur lesquelles *tous* les annotateurs étaient d'accord. Ce sont les labels les plus fiables.

| Étape | Résultat |
|---|---|
| Phrases brutes | 2 264 |
| Doublons exacts retirés | 5 |
| Phrases avec labels contradictoires | 0 |
| **Total utilisé** | **2 259** |
| Répartition des classes | 61 % neutral · 25 % positive · 13 % negative |
| Split stratifié (graine 42) | **train 1 807** · **val 226** · **test 226** |

> 💡 **Pourquoi le macro-F1 ?** Avec 61 % de « neutral », un modèle qui répond toujours « neutral » obtient déjà 61 % d'accuracy sans rien comprendre (ligne 01). Le **macro-F1** fait la moyenne simple des F1 des trois classes : une classe ignorée fait chuter le score. C'est notre métrique principale.

> 💡 **Pourquoi stratifier ?** Pour que chaque partie (train, val, test) garde les mêmes proportions de classes. Sans ça, la classe minoritaire (negative, 13 %) pourrait être sous-représentée dans le test.

---

## 🧠 Les notions clés, expliquées simplement

<details>
<summary><b>🔤 Tokenizer et chat template</b></summary>

<br>

Un LLM ne lit pas de texte, seulement des **numéros de tokens**. Le **tokenizer** découpe le texte en morceaux et donne à chacun son numéro.

Un modèle *Instruct* a aussi appris un **format de conversation** précis, avec des tokens spéciaux qui marquent les rôles. Le **chat template** transforme une liste de messages en ce format :

```
<|start_header_id|>system<|end_header_id|>
Classify the sentiment ... Answer with exactly one word: positive, negative, or neutral.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
Operating profit rose to EUR 13.1 mn from EUR 8.7 mn.<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
positive<|eot_id|>
```

- `<|eot_id|>` indique la fin d'un message : c'est ce qui permet au modèle de **s'arrêter**.
- Le **même** template et la **même** instruction sont utilisés à l'entraînement et à l'évaluation.
- Le fine-tuning **ne modifie pas** le tokenizer : il est identique avant et après.

**Longueur mesurée** : 202 tokens au maximum (template inclus) → `max_seq_length = 256`. Aucun exemple n'est coupé, et la mémoire GPU reste faible.

</details>

<details>
<summary><b>🧩 LoRA : entraîner 0,75 % des paramètres</b></summary>

<br>

Au lieu de modifier une grande matrice de poids **W** (par exemple 3072 × 3072), LoRA la **gèle** et ajoute à côté deux petites matrices :

- **A** (16 × 3072) : compresse l'information vers 16 dimensions ;
- **B** (3072 × 16) : la décompresse.

```mermaid
flowchart LR
    X["Entrée x"] --> W["W<br/>figée 🔒"]
    X --> A["A<br/>entraînable"]
    A --> B["B<br/>entraînable"]
    W --> S(("+"))
    B -->|"× α/r"| S
    S --> H["Sortie h"]
```

**Sortie = W·x + (α/r)·B·A·x**

| Réglage | Rôle | Valeur |
|---|---|---|
| **r** (rang) | Taille de A et B = capacité de l'adaptateur | 16 |
| **α** (lora_alpha) | Échelle de la correction (via α/r). ⚠️ Ce n'est **pas** le learning rate | 16 |
| **target_modules** | Matrices qui reçoivent une paire A/B | les 7 couches linéaires de chaque bloc |

Les 7 matrices ciblées dans chacune des 28 couches :
- **attention** : `q_proj`, `k_proj`, `v_proj`, `o_proj`
- **MLP** : `gate_proj`, `up_proj`, `down_proj`

→ 196 paires A/B ≈ **24 millions de paramètres entraînables**, soit **~0,75 %** des 3,2 milliards du modèle. Les poids d'origine ne changent jamais.

</details>

<details>
<summary><b>⚡ QLoRA : le « Q » de quantification</b></summary>

<br>

| Élément | Précision | Rôle |
|---|---|---|
| Modèle de base | **4 bits** (NF4), figé | ~2 Go de VRAM au lieu de ~6,5 Go en 16 bits |
| Matrices A et B | 16 bits | Les seules qui apprennent |
| Optimiseur | AdamW **8 bits** | États de l'optimiseur 4× plus légers |

Avec le **gradient checkpointing** d'Unsloth, l'entraînement tient en **4,5 Go de VRAM**, sur un GPU de laptop.

</details>

<details>
<summary><b>🎯 Le masquage de la loss : n'apprendre que la réponse</b></summary>

<br>

Un exemple d'entraînement fait ~100 tokens, mais la réponse n'en fait que **2** (`positive` + `<|eot_id|>`).

Sans masquage, 98 % de l'apprentissage porterait sur la prédiction de l'instruction et de la phrase, qui sont *fournies* au modèle à l'utilisation. Avec `train_on_responses_only`, tout ce qui précède la réponse reçoit le label **-100**, ignoré par la fonction de loss.

La loss est l'**entropie croisée** : si le modèle donne 35 % au bon label, loss = −log(0,35) ≈ 1,05 ; s'il donne 99 %, loss ≈ 0,01.

</details>

<details>
<summary><b>🆚 Zero-shot, few-shot et fine-tuning</b></summary>

<br>

| | Zero-shot | Few-shot | Fine-tuning QLoRA |
|---|---|---|---|
| Ce que reçoit le modèle | Instruction + phrase | Instruction + **6 exemples résolus** + phrase | Instruction + phrase |
| Où « apprend »-il ? | Nulle part | Dans le **prompt**, le temps d'une requête | Dans les **poids** (l'adaptateur), durablement |
| Poids modifiés ? | Non | Non | Oui : A et B uniquement |
| Exemples utilisés | 0 | 6 | 1 807 |

À l'évaluation, le modèle fine-tuné reçoit **exactement le même prompt que le zero-shot**. Le label n'est utilisé qu'**à l'entraînement**, comme « corrigé » pour calculer la loss.

</details>

---

## 🏋️ Entraînement

### Configuration

| Catégorie | Paramètre | Valeur |
|---|---|---|
| **Modèle** | Base | `unsloth/Llama-3.2-3B-Instruct-bnb-4bit` (local, 4 bits) |
| | `max_seq_length` | 256 |
| **LoRA** | r / α / dropout | 16 / 16 / 0 |
| | target_modules | q, k, v, o, gate, up, down |
| **Optimisation** | Learning rate | 2e-4 (warmup 10 étapes, décroissance linéaire) |
| | Batch | 8 × 2 (accumulation) = **16 effectif** |
| | Optimiseur | AdamW 8 bits, weight decay 0,01 |
| | Epochs | **1** (choisi sur la validation, voir ci-dessous) |
| | Graine | 42 |
| **Matériel** | GPU | NVIDIA RTX 4060 Laptop (8 Go) |
| | VRAM max | 4,47 Go |
| | Durée | ~5 min (1 epoch) · 9,9 min (2 epochs) |

### Choix du nombre d'epochs (sur la validation, jamais sur le test)

Un premier entraînement de **2 epochs** montre que la loss de validation atteint son minimum **pendant la 1re epoch**, puis remonte alors que la loss d'entraînement continue de baisser vers 0 : un **léger surapprentissage**.

| Étape | Epoch | Loss de validation |
|:---:|:---:|:---:|
| 25 | 0,2 | 0,0230 |
| 50 | 0,4 | **0,0048** ← minimum |
| 75 | 0,7 | 0,0944 (pic isolé, bruit) |
| 100 | 0,9 | 0,0105 |
| 125 | 1,1 | **0,0048** ← minimum |
| 150 | 1,3 | 0,0082 |
| 175 | 1,5 | 0,0077 |
| 200 | 1,8 | 0,0326 ↑ |
| 226 | 2,0 | 0,0381 ↑ |

On compare donc 1 et 2 epochs **sur la validation** :

| Modèle (évalué sur val) | Macro-F1 val | Erreurs |
|---|:---:|:---:|
| Llama de base, zero-shot | 0,911 | 18 |
| QLoRA, 2 epochs | 0,973 | 5 |
| **QLoRA, 1 epoch** ✅ | **1,000** | **0** |

→ **1 epoch** est retenue : meilleur score, deux fois moins d'entraînement, cohérent avec la courbe de loss. Ce modèle est ensuite évalué **une seule fois** sur le test : **0,987**. L'écart avec la validation (1,000) est attendu : le modèle a été *choisi* parce qu'il était le meilleur sur val, ce qui rend ce score légèrement optimiste.

---

## 📁 Structure du dépôt

```
llama-qlora-finsentiment/
├── models/                          # modèle de base 4 bits (non versionné)
├── outputs/                         # adaptateurs entraînés (non versionné)
│   ├── qlora_r16_e1/adapter/        #   ✅ adaptateur retenu (1 epoch)
│   └── qlora_r16_e2/adapter/        #   adaptateur 2 epochs
└── our_work/
    ├── Data/                        # données (non versionnées, licence)
    │   ├── Sentences_AllAgree.txt
    │   └── Processed/               #   train.jsonl · val.jsonl · test.jsonl
    ├── Notebooks/
    │   └── 01_data_exploration.ipynb
    ├── src/
    │   ├── testing_importing_data.py   # lecture du fichier brut
    │   ├── prepare_data.py             # nettoyage + split + vérifications
    │   ├── evaluation.py               # métriques communes à tous les systèmes
    │   ├── classical_baselines.py      # 01 majoritaire · 02 TF-IDF
    │   ├── llama_baseline.py           # 03 zero-shot · 04 few-shot
    │   ├── train_qlora.py              # entraînement QLoRA
    │   └── evaluate_qlora.py           # évaluation base / base + adaptateur
    └── results/                     # métriques (JSON) et prédictions (CSV)
```

> 💡 **Principe clé** : tous les systèmes passent par **la même fonction d'évaluation** (`evaluation.py`) et les Llama par **la même fonction de génération** (`run_llama`). La comparaison est donc équitable : seul le système change.

---

## 🚀 Reproduire le projet

### 1. Environnement

Testé sous **Windows + WSL2 (Ubuntu)**, pilote NVIDIA 621.47 (CUDA 13.5), Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install unsloth scikit-learn pandas
```

> ⚠️ Le pilote NVIDIA doit supporter la version de CUDA de PyTorch. Avec un pilote limité à CUDA 12.x, mettre à jour le pilote **côté Windows** (jamais dans WSL).

### 2. Données et modèle

1. Télécharger `FinancialPhraseBank-v1.0.zip` depuis le [dépôt Hugging Face du dataset](https://huggingface.co/datasets/takala/financial_phrasebank/tree/main/data) et placer `Sentences_AllAgree.txt` dans `our_work/Data/`.
2. Télécharger [`unsloth/Llama-3.2-3B-Instruct-bnb-4bit`](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-bnb-4bit) dans `models/llama-3.2-3b-instruct-4bit/`.

### 3. Pipeline (depuis le dossier `our_work/`)

```bash
python -m src.prepare_data          # nettoyage + split → Data/Processed/
python -m src.classical_baselines   # 01 et 02
python -m src.llama_baseline        # 03 et 04
python -m src.train_qlora           # entraînement → outputs/
python -m src.evaluate_qlora        # évaluation (régler ADAPTER_NAME et SPLIT en haut du fichier)
```

Les scripts Llama tournent en **mode hors ligne** (`HF_HUB_OFFLINE=1`) : tout est lu depuis le disque.

---

## ⚠️ Limites et honnêteté

- **Petit jeu de test** : 226 phrases, dont 31 négatives. Une erreur de plus ou de moins fait varier le F1 d'une classe de plusieurs points.
- **Sous-ensemble facile** : « 100 % d'accord » contient les phrases les moins ambiguës. Les scores seraient plus bas sur les sous-ensembles 50 % ou 66 %.
- **Quasi-doublons** : le dataset contient beaucoup de phrases construites sur le même modèle avec des chiffres différents. Leur présence à la fois dans le train et le test peut gonfler les scores. *(Vérification en cours.)*
- **Une seule graine d'entraînement** : la variance entre plusieurs entraînements n'est pas encore mesurée.
- **Contamination possible** : le dataset est public depuis 2014 ; le modèle de base a pu le voir pendant son pré-entraînement.

---

## 🛣️ Prochaines étapes

- [ ] Mesurer les **quasi-doublons** entre train et test
- [ ] **Intervalles de confiance** (bootstrap) et **test de McNemar** (zero-shot vs QLoRA)
- [ ] **Analyse des 3 erreurs** restantes
- [ ] **Généralisation** sur un jeu hors distribution (tweets financiers)
- [ ] **Oubli catastrophique** : échantillon MMLU avant / après
- [ ] **Ablations** : r ∈ {4, 8, 16, 64}, plusieurs graines
- [ ] **Export GGUF** pour utiliser le modèle dans Ollama

---

## 📚 Références et licence

- **Données** : Malo, P., Sinha, A., Korhonen, P., Wallenius, J. & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* Journal of the Association for Information Science and Technology. Licence **CC BY-NC-SA 3.0** — les fichiers `results/*_predictions.csv` contiennent des phrases du dataset et sont soumis à la même licence.
- **LoRA** : Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models.*
- **QLoRA** : Dettmers et al. (2023), *QLoRA: Efficient Finetuning of Quantized LLMs.*
- **Outils** : [Unsloth](https://github.com/unslothai/unsloth), Hugging Face Transformers, TRL, PEFT, scikit-learn.
- **Modèle** : Llama 3.2 3B Instruct (Meta), soumis à la licence Llama 3.2.

<div align="center">

---

**Saad Charifi** — Étudiant ingénieur en informatique (option Big Data), orienté finance de marché et IA

</div>