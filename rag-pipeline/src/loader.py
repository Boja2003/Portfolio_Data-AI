"""
loader.py
---------
Charge et découpe des documents PDF ou TXT en chunks.
"""

import os
import re
from pathlib import Path
from typing import List, Dict

import PyPDF2


def load_pdf(path: str) -> str:
    """Extrait le texte brut d'un PDF."""
    text = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text.append(content)
    return "\n".join(text)


def load_txt(path: str) -> str:
    """Charge un fichier texte."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_document(path: str) -> str:
    """Charge un document selon son extension."""
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    elif ext in (".txt", ".md"):
        return load_txt(path)
    else:
        raise ValueError(f"Format non supporté : {ext}. Utilisez PDF, TXT ou MD.")


def clean_text(text: str) -> str:
    """Nettoie le texte extrait."""
    # Supprime les espaces multiples et les lignes vides consécutives
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
    source: str = "unknown"
) -> List[Dict]:
    """
    Découpe le texte en chunks avec overlap.

    Args:
        text: Texte à découper
        chunk_size: Nombre de mots par chunk
        overlap: Nombre de mots de chevauchement entre chunks
        source: Nom du fichier source (pour la traçabilité)

    Returns:
        Liste de dicts {text, source, chunk_id}
    """
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    chunk_id = 0

    for i in range(0, len(words), step):
        chunk_words = words[i: i + chunk_size]
        if len(chunk_words) < 20:  # Ignore les micro-chunks
            continue
        chunks.append({
            "text": " ".join(chunk_words),
            "source": source,
            "chunk_id": chunk_id,
        })
        chunk_id += 1

    return chunks


def load_documents_from_folder(folder: str, chunk_size: int = 500, overlap: int = 50) -> List[Dict]:
    """
    Charge tous les documents d'un dossier et les découpe en chunks.

    Args:
        folder: Chemin vers le dossier contenant les documents
        chunk_size: Taille des chunks en mots
        overlap: Chevauchement entre chunks

    Returns:
        Liste de tous les chunks de tous les documents
    """
    all_chunks = []
    supported = {".pdf", ".txt", ".md"}
    folder_path = Path(folder)

    files = [f for f in folder_path.iterdir() if f.suffix.lower() in supported]
    if not files:
        raise FileNotFoundError(f"Aucun document trouvé dans {folder}")

    for file_path in files:
        print(f"  Chargement : {file_path.name}")
        raw = load_document(str(file_path))
        clean = clean_text(raw)
        chunks = chunk_text(clean, chunk_size, overlap, source=file_path.name)
        all_chunks.extend(chunks)
        print(f"    → {len(chunks)} chunks générés")

    print(f"\nTotal : {len(all_chunks)} chunks depuis {len(files)} document(s)")
    return all_chunks
