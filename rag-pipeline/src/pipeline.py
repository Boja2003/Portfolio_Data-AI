"""
pipeline.py
-----------
Orchestre les 3 étapes du RAG :
1. Indexation (loader → vectorstore)
2. Retrieval (vectorstore.search)
3. Generation (generator)
"""

import os
from typing import List, Dict, Optional

from .loader import load_documents_from_folder
from .vectorstore import VectorStore
from .generator import generate_answer_claude, generate_answer_local


INDEX_PATH = "data/index"


class RAGPipeline:
    """
    Pipeline RAG complet : indexation, recherche et génération.

    Utilisation :
        pipeline = RAGPipeline(api_key="sk-ant-...")
        pipeline.index_documents("data/sample_docs")
        result = pipeline.query("Quelle est la politique de remboursement ?")
        print(result["answer"])
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        top_k: int = 5,
        chunk_size: int = 500,
        overlap: int = 50,
        backend: str = "auto",
    ):
        """
        Args:
            api_key   : Clé API Anthropic (ou variable d'env ANTHROPIC_API_KEY)
            top_k     : Nombre de chunks à récupérer par requête
            chunk_size: Taille des chunks en mots
            overlap   : Chevauchement entre chunks
            backend   : "auto" (FAISS si dispo, sinon TF-IDF) | "faiss" | "tfidf"
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.vectorstore = VectorStore(backend=backend)
        self.is_indexed = False

    def index_documents(self, folder: str, save: bool = True) -> int:
        """
        Indexe tous les documents d'un dossier.

        Args:
            folder: Chemin vers le dossier des documents
            save: Si True, sauvegarde l'index sur disque

        Returns:
            Nombre de chunks indexés
        """
        print(f"\n=== ÉTAPE 1 : Chargement des documents depuis '{folder}' ===")
        chunks = load_documents_from_folder(folder, self.chunk_size, self.overlap)

        print(f"\n=== ÉTAPE 2 : Création de l'index vectoriel ===")
        self.vectorstore.build(chunks)

        if save:
            self.vectorstore.save(INDEX_PATH)

        self.is_indexed = True
        return len(chunks)

    def load_index(self, path: str = INDEX_PATH) -> None:
        """Charge un index existant depuis le disque."""
        self.vectorstore.load(path)
        self.is_indexed = True

    def query(self, question: str) -> Dict:
        """
        Répond à une question via RAG.

        Args:
            question: Question en langage naturel

        Returns:
            Dict {answer, sources, chunks_used, retrieved_chunks}
        """
        if not self.is_indexed:
            raise RuntimeError("Aucun index chargé. Appelez index_documents() ou load_index().")

        print(f"\n=== ÉTAPE 3 : Retrieval pour '{question[:60]}...' ===")
        retrieved = self.vectorstore.search(question, top_k=self.top_k)

        print(f"  {len(retrieved)} chunks récupérés")
        for i, chunk in enumerate(retrieved, 1):
            print(f"  [{i}] Score: {chunk['score']:.3f} | Source: {chunk['source']}")

        print(f"\n=== ÉTAPE 4 : Génération de la réponse ===")
        if self.api_key:
            result = generate_answer_claude(question, retrieved, self.api_key)
        else:
            print("  (Mode local — pas de clé API Anthropic détectée)")
            result = generate_answer_local(question, retrieved)

        result["retrieved_chunks"] = retrieved
        return result

    def evaluate(self, qa_pairs: List[Dict]) -> Dict:
        """
        Évalue le pipeline sur des paires question/réponse attendue.
        Métriques : hit rate (la bonne source est-elle dans les top_k résultats ?)

        Args:
            qa_pairs: Liste de {question, expected_source}

        Returns:
            Dict {hit_rate, results}
        """
        hits = 0
        results = []

        for qa in qa_pairs:
            retrieved = self.vectorstore.search(qa["question"], top_k=self.top_k)
            sources_found = [c["source"] for c in retrieved]
            hit = qa["expected_source"] in sources_found
            hits += int(hit)
            results.append({
                "question": qa["question"],
                "expected_source": qa["expected_source"],
                "sources_found": sources_found,
                "hit": hit,
                "top_score": retrieved[0]["score"] if retrieved else 0,
            })

        hit_rate = hits / len(qa_pairs) if qa_pairs else 0
        print(f"\nHit Rate @{self.top_k}: {hit_rate:.2%} ({hits}/{len(qa_pairs)})")
        return {"hit_rate": hit_rate, "results": results}
