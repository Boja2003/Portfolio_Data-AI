"""
streamlit_app.py
----------------
Interface web Streamlit pour le pipeline RAG.
Lance avec : streamlit run app/streamlit_app.py
"""

import os
import sys
import time

import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pipeline import RAGPipeline, INDEX_PATH

# ── Config page ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Pipeline",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 RAG Pipeline — Question/Réponse sur vos documents")
st.caption("Retrieval Augmented Generation · sentence-transformers + FAISS + Mistral-7B")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    hf_token = st.text_input(
        "Clé API Anthropic (optionnel)",
        type="password",
        help="Obtenez une clé sur https://console.anthropic.com/\nSans clé, le mode local retourne les chunks directement.",
        placeholder="sk-ant-...",
    )

    st.divider()

    st.subheader("📂 Indexation")
    docs_folder = st.text_input(
        "Dossier des documents",
        value="data/sample_docs",
        help="Chemin relatif vers le dossier contenant vos PDF ou TXT"
    )

    col1, col2 = st.columns(2)
    with col1:
        chunk_size = st.slider("Chunk size", 100, 1000, 500, 50)
    with col2:
        overlap = st.slider("Overlap", 0, 200, 50, 10)

    top_k = st.slider("Top K résultats", 1, 10, 5)

    if st.button("🚀 Indexer les documents", type="primary", use_container_width=True):
        with st.spinner("Indexation en cours..."):
            try:
                pipeline = RAGPipeline(
                    api_key=hf_token or None,
                    top_k=top_k,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
                n = pipeline.index_documents(docs_folder)
                st.session_state["pipeline"] = pipeline
                st.success(f"✅ {n} chunks indexés !")
            except Exception as e:
                st.error(f"Erreur : {e}")

    if os.path.exists(INDEX_PATH) and "pipeline" not in st.session_state:
        if st.button("📥 Charger l'index existant", use_container_width=True):
            with st.spinner("Chargement..."):
                pipeline = RAGPipeline(api_key=hf_token or None, top_k=top_k)
                pipeline.load_index(INDEX_PATH)
                st.session_state["pipeline"] = pipeline
                st.success("Index chargé !")

    st.divider()
    st.caption("**Stack technique**")
    st.caption("🤗 sentence-transformers (embeddings)")
    st.caption("⚡ FAISS (vector store)")
    st.caption("🤖 Claude (Anthropic API) (génération)")
    st.caption("🖥️ Streamlit (interface)")

# ── Main area ─────────────────────────────────────────────────────────────────
if "pipeline" not in st.session_state:
    st.info("👈 Indexez vos documents ou chargez un index existant depuis la barre latérale.")
    st.markdown("""
    ### Comment ça marche ?

    ```
    Documents PDF/TXT
          │
          ▼
    ┌─────────────────────────────────────────┐
    │  1. CHUNKING                            │
    │  Découpe les documents en passages      │
    │  de ~500 mots avec chevauchement        │
    └─────────────────────────────────────────┘
          │
          ▼
    ┌─────────────────────────────────────────┐
    │  2. EMBEDDING                           │
    │  sentence-transformers encode chaque    │
    │  chunk en vecteur de dimension 384      │
    └─────────────────────────────────────────┘
          │
          ▼
    ┌─────────────────────────────────────────┐
    │  3. INDEXATION FAISS                    │
    │  Les vecteurs sont stockés dans un      │
    │  index pour la recherche rapide         │
    └─────────────────────────────────────────┘
          │
          ▼  (à la question de l'utilisateur)
    ┌─────────────────────────────────────────┐
    │  4. RETRIEVAL                           │
    │  La question est encodée et les         │
    │  chunks les plus similaires récupérés   │
    └─────────────────────────────────────────┘
          │
          ▼
    ┌─────────────────────────────────────────┐
    │  5. GÉNÉRATION (Mistral-7B)             │
    │  Le LLM génère une réponse ancrée       │
    │  dans le contexte récupéré              │
    └─────────────────────────────────────────┘
    ```
    """)
    st.stop()

# Interface Q&A
pipeline: RAGPipeline = st.session_state["pipeline"]

if pipeline.api_key:
    st.success("🤖 Mode LLM activé (Claude via Anthropic API)")
else:
    st.warning("⚠️ Mode local activé — ajoutez une clé Anthropic pour activer Claude")

st.subheader("💬 Posez votre question")

# Historique de conversation
if "history" not in st.session_state:
    st.session_state["history"] = []

# Affiche l'historique
for item in st.session_state["history"]:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        st.write(item["answer"])
        with st.expander("📄 Sources utilisées"):
            for chunk in item["chunks"]:
                st.markdown(f"**{chunk['source']}** (score: {chunk['score']:.3f})")
                st.caption(chunk["text"][:300] + "...")
                st.divider()

# Input
question = st.chat_input("Votre question sur les documents...")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche et génération en cours..."):
            start = time.time()
            try:
                result = pipeline.query(question)
                elapsed = time.time() - start

                st.write(result["answer"])

                col1, col2, col3 = st.columns(3)
                col1.metric("⏱️ Temps", f"{elapsed:.1f}s")
                col2.metric("📄 Chunks utilisés", result["chunks_used"])
                col3.metric("📁 Sources", len(result["sources"]))

                with st.expander("📄 Chunks récupérés (contexte envoyé au LLM)"):
                    for i, chunk in enumerate(result["retrieved_chunks"], 1):
                        st.markdown(f"**Chunk {i} — {chunk['source']}** | Score: `{chunk['score']:.3f}`")
                        st.caption(chunk["text"][:400] + "...")
                        st.divider()

                st.session_state["history"].append({
                    "question": question,
                    "answer": result["answer"],
                    "chunks": result["retrieved_chunks"],
                })

            except Exception as e:
                st.error(f"Erreur : {e}")
