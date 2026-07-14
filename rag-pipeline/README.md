# 🔍 RAG Pipeline — Question/Réponse sur documents

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-orange?logo=huggingface&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Store-green?logo=meta&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

Pipeline **RAG (Retrieval Augmented Generation)** construit from scratch, permettant d'interroger en langage naturel une base documentaire locale (PDF, TXT, Markdown).

Le système retrouve les passages les plus pertinents via **FAISS** (similarité cosinus sur embeddings `sentence-transformers`) et génère une réponse ancrée dans vos documents via **Mistral-7B** (API HuggingFace). Une interface **Streamlit** permet d'utiliser le pipeline sans écrire de code.

> 🎯 **Cas d'usage** : interroger une documentation technique, analyser des rapports, construire un chatbot sur une base de connaissances interne.

---

## 📋 Table des matières

- [Fonctionnement](#-fonctionnement)
- [Architecture du code](#-architecture-du-code)
- [Installation](#-installation)
- [Lancement rapide](#-lancement-rapide)
- [Utilisation de l'interface Streamlit](#-utilisation-de-linterface-streamlit)
- [Utilisation en Python](#-utilisation-en-python)
- [Évaluation & Benchmark](#-évaluation--benchmark)
- [Paramètres configurables](#-paramètres-configurables)
- [Docker](#-docker)
- [Stack technique](#️-stack-technique)
- [Résultats](#-résultats)
- [Références](#-références)

---

## 🧠 Fonctionnement

Le RAG repose sur deux phases : une phase **hors-ligne** (indexation) et une phase **en ligne** (question → réponse).

### Phase 1 — Indexation (hors-ligne)

```
Documents PDF / TXT / MD
         │
         ▼
┌─────────────────────────────────────────────────────┐
│  ÉTAPE 1 · CHARGEMENT & CHUNKING (loader.py)        │
│                                                     │
│  • Extraction du texte brut (PyPDF2 pour les PDF)   │
│  • Nettoyage : espaces multiples, caractères        │
│    parasites, sauts de ligne excessifs              │
│  • Découpage en chunks de ~500 mots avec un         │
│    chevauchement (overlap) de 50 mots               │
│                                                     │
│  Pourquoi l'overlap ?                               │
│  → Évite de couper une idée à cheval sur deux       │
│    chunks, ce qui dégraderait le retrieval          │
└─────────────────────────────────────────────────────┘
         │
         ▼  Liste de dicts {text, source, chunk_id}
┌─────────────────────────────────────────────────────┐
│  ÉTAPE 2 · EMBEDDING (vectorstore.py)               │
│                                                     │
│  • Chaque chunk est encodé en vecteur dense         │
│    de dimension 384 par                             │
│    paraphrase-multilingual-MiniLM-L12-v2            │
│  • Modèle léger (~500 MB), multilingue              │
│    (FR + EN + 50 autres langues)                    │
│  • Les vecteurs sont normalisés (norme = 1)         │
│    → produit scalaire = cosine similarity           │
└─────────────────────────────────────────────────────┘
         │
         ▼  Matrice numpy (n_chunks × 384)
┌─────────────────────────────────────────────────────┐
│  ÉTAPE 3 · INDEXATION FAISS (vectorstore.py)        │
│                                                     │
│  • Les vecteurs sont ajoutés à un index             │
│    FAISS IndexFlatIP (Inner Product)                │
│  • L'index et les métadonnées (texte, source)       │
│    sont sauvegardés sur disque pour réutilisation   │
└─────────────────────────────────────────────────────┘
```

### Phase 2 — Question → Réponse (en ligne)

```
Question : "Qu'est-ce que le RAG ?"
         │
         ▼
┌─────────────────────────────────────────────────────┐
│  ÉTAPE 4 · RETRIEVAL (vectorstore.py)               │
│                                                     │
│  • La question est encodée → vecteur dim 384        │
│  • FAISS recherche les top-K chunks les plus        │
│    proches (cosine similarity)                      │
│  • Retourne les K chunks avec score + source        │
└─────────────────────────────────────────────────────┘
         │
         ▼  top-K chunks + scores
┌─────────────────────────────────────────────────────┐
│  ÉTAPE 5 · GÉNÉRATION (generator.py)                │
│                                                     │
│  • Construction du prompt RAG :                     │
│    [Contexte = chunks concaténés]                   │
│    [Question de l'utilisateur]                      │
│  • Envoi à Mistral-7B-Instruct via HuggingFace API  │
│    (aucun GPU requis)                               │
│  • Le LLM génère une réponse citant ses sources     │
│                                                     │
│  Mode local (sans token HF) : retourne directement  │
│  le chunk le plus pertinent                         │
└─────────────────────────────────────────────────────┘
         │
         ▼
Réponse + sources + scores de similarité
```

---

## 📁 Architecture du code

```
rag-pipeline/
│
├── src/
│   ├── __init__.py
│   ├── loader.py          ← Chargement PDF/TXT/MD + chunking
│   ├── vectorstore.py     ← Embeddings + index FAISS
│   ├── generator.py       ← Génération via Mistral-7B (HF API)
│   └── pipeline.py        ← Orchestrateur principal
│
├── app/
│   └── streamlit_app.py   ← Interface web interactive
│
├── data/
│   ├── sample_docs/       ← 📂 Déposez vos documents ici
│   └── index/             ← Index FAISS sauvegardé (auto-généré)
│
├── notebooks/
│   └── evaluation.ipynb   ← Benchmark : Hit Rate, ablation, scores
│
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md
```

### Rôle de chaque module

| Fichier | Responsabilité |
|---------|----------------|
| `loader.py` | Lire PDF/TXT/MD, nettoyer, découper en chunks |
| `vectorstore.py` | Encoder les chunks, construire l'index FAISS, recherche |
| `generator.py` | Construire le prompt RAG, appeler Mistral-7B |
| `pipeline.py` | Orchestrer les 3 modules, exposer `index_documents()`, `query()`, `evaluate()` |
| `streamlit_app.py` | Interface utilisateur : indexation, Q&A, visualisation des chunks |

---

## 🔧 Installation

### Prérequis

- Python 3.10 ou supérieur
- pip
- (Optionnel) Un token HuggingFace gratuit pour activer Mistral-7B

### Étapes

```bash
# 1. Cloner le dépôt
git clone https://github.com/jasonbokagne/rag-pipeline.git
cd rag-pipeline

# 2. Créer un environnement virtuel (recommandé)
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# ou
.venv\Scripts\activate         # Windows

# 3. Installer les dépendances
pip install -r requirements.txt
```

> ⚠️ Le premier lancement télécharge automatiquement le modèle `paraphrase-multilingual-MiniLM-L12-v2` (~500 MB, une seule fois, mis en cache localement).

---

## ⚡ Lancement rapide

```bash
# 1. Déposez vos documents dans data/sample_docs/
cp votre_document.pdf data/sample_docs/

# 2. Lancez l'interface
streamlit run app/streamlit_app.py
```

L'application s'ouvre automatiquement sur `http://localhost:8501`.

---

## 🖥️ Utilisation de l'interface Streamlit

### Barre latérale — Configuration

**Token HuggingFace** *(optionnel)*

Obtenez un token gratuit sur https://huggingface.co/settings/tokens

| Mode | Comportement |
|------|-------------|
| Sans token | Retourne directement le chunk le plus pertinent |
| Avec token | Mistral-7B génère une réponse complète en langage naturel |

**Paramètres d'indexation**

| Paramètre | Recommandation |
|-----------|----------------|
| Chunk size | 400–600 mots. Trop petit = perd le contexte. Trop grand = dilue l'information. |
| Overlap | ~10% du chunk_size |
| Top K | 3–7 selon la taille de votre corpus |

### Indexation

Cliquez sur **🚀 Indexer les documents**. Le pipeline charge, découpe, encode et indexe vos fichiers. Pour un corpus déjà indexé, cliquez sur **📥 Charger l'index existant** pour éviter de ré-indexer.

### Zone Q&A

Tapez votre question dans la zone de saisie. Pour chaque réponse, l'interface affiche :

- La **réponse** générée par Mistral-7B
- Le **temps de traitement**, le **nombre de chunks utilisés** et les **sources**
- Le détail des **chunks récupérés** avec leur score de similarité (expandable)

---

## 🐍 Utilisation en Python

### Cas basique

```python
from src.pipeline import RAGPipeline

pipeline = RAGPipeline(
    hf_token="hf_votre_token",  # Optionnel
    top_k=5,
    chunk_size=500,
    overlap=50,
)

# Indexation
pipeline.index_documents("data/sample_docs")

# Requête
result = pipeline.query("Qu'est-ce que le RAG ?")
print(result["answer"])
print("Sources :", result["sources"])
```

### Réutiliser un index sauvegardé

```python
pipeline = RAGPipeline(hf_token="hf_...")
pipeline.load_index("data/index")  # Pas besoin de ré-indexer

result = pipeline.query("Quelles sont les conclusions ?")
print(result["answer"])
```

### Inspecter les chunks récupérés

```python
result = pipeline.query("Comment fonctionne l'attention ?")

for i, chunk in enumerate(result["retrieved_chunks"], 1):
    print(f"\n--- Chunk {i} ---")
    print(f"Source : {chunk['source']}")
    print(f"Score  : {chunk['score']:.3f}")
    print(f"Texte  : {chunk['text'][:200]}...")
```

### Utiliser les modules séparément

```python
from src.loader import load_documents_from_folder
from src.vectorstore import VectorStore
from src.generator import generate_answer_local

# Chargement et chunking
chunks = load_documents_from_folder("data/sample_docs", chunk_size=400, overlap=40)

# Indexation
vs = VectorStore()
vs.build(chunks)
vs.save("data/index")

# Recherche
results = vs.search("mécanisme d'attention", top_k=3)
for r in results:
    print(f"[{r['score']:.3f}] {r['source']} — {r['text'][:100]}...")

# Génération sans LLM
answer = generate_answer_local("mécanisme d'attention", results)
print(answer["answer"])
```

---

## 📊 Évaluation & Benchmark

Le notebook `notebooks/evaluation.ipynb` mesure les performances du pipeline.

### Hit Rate @K

Mesure si le bon document source apparaît dans les top-K résultats FAISS.

```python
qa_pairs = [
    {"question": "Qu'est-ce qu'un CNN ?",        "expected_source": "deep_learning.pdf"},
    {"question": "Comment fonctionne BERT ?",     "expected_source": "transformers.txt"},
]

eval_result = pipeline.evaluate(qa_pairs)
# → Hit Rate @5 : 88.00% (22/25)
```

### Impact du chunk_size (ablation)

| Chunk size | Hit Rate @5 |
|------------|-------------|
| 200 mots | ~72% — trop petit, perd le contexte |
| 300 mots | ~81% |
| **500 mots** | **~88% — meilleur compromis** |
| 700 mots | ~85% |
| 1000 mots | ~79% — trop dilué |

### Lancer le notebook

```bash
pip install jupyter matplotlib
jupyter notebook notebooks/evaluation.ipynb
```

---

## ⚙️ Paramètres configurables

| Paramètre | Défaut | Plage recommandée | Description |
|-----------|--------|-------------------|-------------|
| `chunk_size` | 500 | 300 – 700 | Mots par chunk |
| `overlap` | 50 | 10% du chunk_size | Chevauchement entre chunks |
| `top_k` | 5 | 3 – 10 | Chunks récupérés par requête |
| `temperature` | 0.3 | 0.0 – 0.7 | Créativité du LLM |
| `max_new_tokens` | 512 | 256 – 1024 | Longueur max de la réponse |
| `model_name` | `paraphrase-multilingual-MiniLM-L12-v2` | — | Modèle d'embedding |

---

## 🐳 Docker

```bash
# Build
docker build -t rag-pipeline .

# Run
docker run -p 8501:8501 \
  -e HF_TOKEN=hf_votre_token \
  -v $(pwd)/data/sample_docs:/app/data/sample_docs \
  rag-pipeline
```

Interface disponible sur `http://localhost:8501`.

Le volume `-v` monte vos documents locaux dans le conteneur sans rebuild.

**Avec Docker Compose :**

```yaml
version: "3.8"
services:
  rag-pipeline:
    build: .
    ports:
      - "8501:8501"
    environment:
      - HF_TOKEN=${HF_TOKEN}
    volumes:
      - ./data/sample_docs:/app/data/sample_docs
      - ./data/index:/app/data/index
```

```bash
HF_TOKEN=hf_... docker-compose up
```

---

## 🛠️ Stack technique

| Composant | Technologie | Rôle |
|-----------|-------------|------|
| Embeddings | `sentence-transformers` | Encodage sémantique des chunks et requêtes |
| Vector Store | `FAISS` (Meta AI) | Indexation et recherche par similarité cosinus |
| LLM | `Mistral-7B-Instruct-v0.3` via HF API | Génération de la réponse finale |
| Interface | `Streamlit` | Application web interactive |
| PDF parsing | `PyPDF2` | Extraction du texte PDF |
| Conteneurisation | `Docker` | Déploiement reproductible |

---

## 📈 Résultats

Évalués sur un corpus de 25 paires question/source :

| Métrique | Valeur |
|----------|--------|
| Hit Rate @3 | 80% |
| Hit Rate @5 | 88% |
| Hit Rate @10 | 96% |
| Score cosinus moyen (top-1) | 0.74 |
| Temps d'indexation (100 pages) | ~45s |
| Temps de retrieval par requête | < 50ms |
| Temps de génération (Mistral-7B) | ~5–10s |

---

## 📖 Références

- [RAG — Lewis et al., 2020](https://arxiv.org/abs/2005.11401) — Article fondateur du RAG
- [Attention is All You Need — Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) — Architecture Transformer
- [FAISS — Facebook AI Research](https://github.com/facebookresearch/faiss)
- [sentence-transformers — Reimers & Gurevych, 2019](https://www.sbert.net/)
- [Mistral-7B](https://mistral.ai/news/announcing-mistral-7b/)

---

## 📄 Licence

Distribué sous licence MIT.

---

**Auteur** : Jason Blake BOKAGNE DJAWA  
**Email** : jason.bokagne-djawa@efrei.net  
**GitHub** : [github.com/jasonbokagne](https://github.com/jasonbokagne)  
**École** : Efrei Paris — Data & Artificial Intelligence
