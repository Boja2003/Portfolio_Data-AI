"""
vectorstore.py
--------------
Deux backends au choix :

  1. FAISS + sentence-transformers (défaut)
     → Embeddings neuronaux denses, multilingues, ~500 MB à télécharger une fois
     → Meilleure qualité sémantique

  2. TF-IDF + cosine similarity (fallback offline)
     → 100 % Python standard, aucun téléchargement
     → Idéal pour tester rapidement ou en environnement sans internet

Sélection automatique : si sentence-transformers est disponible → FAISS,
sinon → TF-IDF.  Peut aussi être forcé via backend="tfidf".
"""

import os
import pickle
from typing import List, Dict

import numpy as np


# ── Détection des backends disponibles ───────────────────────────────────────
try:
    import faiss
    from sentence_transformers import SentenceTransformer
    _FAISS_AVAILABLE = True
except ImportError:
    _FAISS_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False


EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# ── Backend FAISS + sentence-transformers ─────────────────────────────────────
class FAISSVectorStore:
    """Index vectoriel dense via sentence-transformers + FAISS."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        print(f"[FAISS] Chargement du modèle : {model_name}")
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks: List[Dict] = []
        self.backend = "faiss"

    def build(self, chunks: List[Dict], batch_size: int = 64) -> None:
        print(f"[FAISS] Encodage de {len(chunks)} chunks...")
        texts = [c["text"] for c in chunks]
        embeddings = self.model.encode(
            texts, batch_size=batch_size,
            show_progress_bar=True, normalize_embeddings=True,
        )
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype(np.float32))
        self.chunks = chunks
        print(f"[FAISS] Index construit : {self.index.ntotal} vecteurs (dim {dim})")

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        if self.index is None:
            raise RuntimeError("Index non construit. Appelez build() d'abord.")
        q_vec = self.model.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, indices = self.index.search(q_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            r = dict(self.chunks[idx])
            r["score"] = float(score)
            results.append(r)
        return results

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)
        print(f"[FAISS] Index sauvegardé dans {path}/")

    def load(self, path: str) -> None:
        self.index = faiss.read_index(os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "chunks.pkl"), "rb") as f:
            self.chunks = pickle.load(f)
        print(f"[FAISS] Index chargé : {self.index.ntotal} vecteurs")


# ── Backend TF-IDF (offline, aucun téléchargement) ───────────────────────────
class TFIDFVectorStore:
    """Index TF-IDF + cosine similarity. Fonctionne sans internet."""

    def __init__(self):
        print("[TF-IDF] Initialisation du vectoriseur (mode offline)")
        self.vectorizer = TfidfVectorizer(
            max_features=20_000,
            ngram_range=(1, 2),  # Unigrammes + bigrammes
            sublinear_tf=True,   # log(tf) pour réduire le poids des mots très fréquents
        )
        self.matrix = None
        self.chunks: List[Dict] = []
        self.backend = "tfidf"

    def build(self, chunks: List[Dict], **kwargs) -> None:
        print(f"[TF-IDF] Indexation de {len(chunks)} chunks...")
        texts = [c["text"] for c in chunks]
        self.matrix = self.vectorizer.fit_transform(texts)
        self.chunks = chunks
        print(f"[TF-IDF] Index construit : {self.matrix.shape[0]} docs × {self.matrix.shape[1]} features")

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        if self.matrix is None:
            raise RuntimeError("Index non construit. Appelez build() d'abord.")
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        top_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] == 0:
                continue
            r = dict(self.chunks[idx])
            r["score"] = float(scores[idx])
            results.append(r)
        return results

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "tfidf.pkl"), "wb") as f:
            pickle.dump({"vectorizer": self.vectorizer, "matrix": self.matrix, "chunks": self.chunks}, f)
        print(f"[TF-IDF] Index sauvegardé dans {path}/")

    def load(self, path: str) -> None:
        with open(os.path.join(path, "tfidf.pkl"), "rb") as f:
            data = pickle.load(f)
        self.vectorizer = data["vectorizer"]
        self.matrix = data["matrix"]
        self.chunks = data["chunks"]
        print(f"[TF-IDF] Index chargé : {len(self.chunks)} chunks")


# ── Factory : sélection automatique du backend ───────────────────────────────
def VectorStore(backend: str = "auto", model_name: str = EMBEDDING_MODEL):
    """
    Retourne le bon backend selon la disponibilité des librairies.

    Args:
        backend    : "auto" | "faiss" | "tfidf"
        model_name : Modèle sentence-transformers (ignoré si backend=tfidf)

    Returns:
        FAISSVectorStore ou TFIDFVectorStore
    """
    if backend == "faiss" or (backend == "auto" and _FAISS_AVAILABLE):
        if not _FAISS_AVAILABLE:
            raise ImportError("faiss et sentence-transformers sont requis pour ce backend.")
        return FAISSVectorStore(model_name)
    elif backend == "tfidf" or (backend == "auto" and _SKLEARN_AVAILABLE):
        if not _SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn est requis pour le backend TF-IDF.")
        return TFIDFVectorStore()
    else:
        raise ImportError(
            "Aucun backend disponible. Installez :\n"
            "  pip install faiss-cpu sentence-transformers  # backend FAISS\n"
            "  pip install scikit-learn                     # backend TF-IDF"
        )
