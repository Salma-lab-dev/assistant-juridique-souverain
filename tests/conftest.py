"""
Configuration pytest partagée : ajoute les modules du projet au chemin
d'import (les scripts du projet utilisent des imports directs, pensés
pour être exécutés depuis la racine — voir README.md), et fournit des
fixtures réutilisables entre les fichiers de test.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for subdir in ["src/ingestion", "src/indexing", "src/rag_core"]:
    sys.path.insert(0, str(ROOT / subdir))


@pytest.fixture
def corpus_temporaire(tmp_path):
    """Crée un mini corpus.jsonl de test (3 articles, dont 1 abrogé),
    isolé du vrai corpus du projet, pour ne jamais dépendre de son état
    ni le modifier pendant les tests."""
    chunks = [
        {
            "id": "code_travail_art_9",
            "code_source": "Code du travail",
            "reference_legale": "Loi n° 65-99",
            "numero_article": "9",
            "livre": "Livre préliminaire",
            "titre": "Titre III",
            "chapitre": None,
            "section": None,
            "page_source": 15,
            "abroge": False,
            "texte": "Est interdite toute discrimination fondée sur le sexe.",
        },
        {
            "id": "code_travail_art_14",
            "code_source": "Code du travail",
            "reference_legale": "Loi n° 65-99",
            "numero_article": "14",
            "livre": "Livre premier",
            "titre": "Titre premier",
            "chapitre": "Chapitre premier",
            "section": None,
            "page_source": 17,
            "abroge": False,
            "texte": "La période d'essai des cadres est de trois mois.",
        },
        {
            "id": "code_travail_art_256",
            "code_source": "Code du travail",
            "reference_legale": "Loi n° 65-99",
            "numero_article": "256",
            "livre": "Livre II",
            "titre": "Titre III",
            "chapitre": "Chapitre IV",
            "section": None,
            "page_source": 94,
            "abroge": True,
            "texte": "(Article abrogé — voir note de bas de page correspondante dans le texte officiel.)",
        },
    ]
    corpus_path = tmp_path / "corpus.jsonl"
    with open(corpus_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return corpus_path


@pytest.fixture
def config_temporaire(tmp_path, corpus_temporaire):
    """Config minimale pointant vers le corpus de test temporaire."""
    return {
        "paths": {
            "corpus_jsonl": str(corpus_temporaire),
            "chroma_persist_dir": str(tmp_path / "chroma_db"),
            "sparse_weights_jsonl": str(tmp_path / "sparse_weights.jsonl"),
        },
        "embedding": {"model_name": "BAAI/bge-m3", "batch_size": 16},
        "chroma": {"collection_name": "test", "distance_metric": "cosine"},
        "retrieval": {"top_k": 5, "confidence_threshold": 0.45},
        "generation": {
            "model_name": "mistral:7b-instruct-q4_0",
            "ollama_host": "http://localhost:11434",
            "temperature": 0.1,
            "max_context_passages": 5,
        },
    }