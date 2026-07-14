"""
generator.py
------------
Génère une réponse à partir du contexte récupéré (chunks).
Deux modes disponibles :
  - API Anthropic (Claude) : réponse LLM complète, nécessite ANTHROPIC_API_KEY
  - Mode local : retourne les chunks directement, sans clé API
"""

from typing import List, Dict, Optional
import os
import json
import urllib.request
import urllib.error


ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_MODEL = "claude-haiku-4-5-20251001"  # Rapide et économique


def build_context(context_chunks: List[Dict]) -> str:
    """Concatène les chunks en un bloc de contexte lisible."""
    parts = []
    for i, chunk in enumerate(context_chunks, 1):
        parts.append(f"[Source {i} – {chunk['source']}]\n{chunk['text']}")
    return "\n\n".join(parts)


def generate_answer_claude(
    query: str,
    context_chunks: List[Dict],
    api_key: str,
    max_tokens: int = 512,
    temperature: float = 0.3,
) -> Dict:
    """
    Génère une réponse via l'API Anthropic (Claude).

    Args:
        query           : Question de l'utilisateur
        context_chunks  : Chunks récupérés par FAISS
        api_key         : Clé API Anthropic (ANTHROPIC_API_KEY)
        max_tokens      : Longueur max de la réponse
        temperature     : Créativité (0 = déterministe)

    Returns:
        Dict {answer, sources, chunks_used}
    """
    context = build_context(context_chunks)

    system_prompt = (
        "Tu es un assistant expert en analyse documentaire. "
        "Tu réponds aux questions en te basant UNIQUEMENT sur le contexte fourni. "
        "Si la réponse n'est pas dans le contexte, dis-le clairement. "
        "Cite toujours la source entre crochets (ex : [Source 1])."
    )

    user_message = f"""Contexte extrait des documents :

{context}

---
Question : {query}"""

    payload = json.dumps({
        "model": CLAUDE_MODEL,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_message}],
    }).encode("utf-8")

    req = urllib.request.Request(
        ANTHROPIC_API_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    answer = data["content"][0]["text"].strip()
    sources = list({c["source"] for c in context_chunks})

    return {
        "answer": answer,
        "sources": sources,
        "chunks_used": len(context_chunks),
        "model": CLAUDE_MODEL,
    }


def generate_answer_local(
    query: str,
    context_chunks: List[Dict],
) -> Dict:
    """
    Mode sans LLM : retourne les passages les plus pertinents formatés.
    Utile pour tester le pipeline sans clé API.

    Args:
        query          : Question de l'utilisateur
        context_chunks : Chunks récupérés par FAISS

    Returns:
        Dict {answer, sources, chunks_used}
    """
    if not context_chunks:
        return {
            "answer": "Aucun document pertinent trouvé pour répondre à cette question.",
            "sources": [],
            "chunks_used": 0,
        }

    lines = ["**Passages les plus pertinents trouvés dans vos documents :**\n"]
    for i, chunk in enumerate(context_chunks[:3], 1):
        lines.append(
            f"**[Source {i} – {chunk['source']} | score : {chunk['score']:.3f}]**\n"
            f"{chunk['text'][:500]}...\n"
        )

    sources = list({c["source"] for c in context_chunks})

    return {
        "answer": "\n".join(lines),
        "sources": sources,
        "chunks_used": len(context_chunks),
        "model": "local (no LLM)",
    }
