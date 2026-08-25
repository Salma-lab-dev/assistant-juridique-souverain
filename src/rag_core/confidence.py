"""
BF4 (partie abstention) - Mécanisme de seuil de confiance.

Le score utilisé pour décider d'une abstention est le score de
similarité cosinus de la recherche SÉMANTIQUE (dense) uniquement, tel
que défini dans le document de conception (BF4 : "seuil de confiance
appliqué au score de similarité retourné par la recherche sémantique").
On n'utilise pas le score RRF de la recherche hybride pour cette
décision, car RRF combine des rangs et n'a pas d'échelle absolue
interprétable comme un niveau de confiance — seul le score sémantique
brut (0 à 1) se prête à un seuillage simple et calibrable
empiriquement (Phase 3).

Deux cas ne déclenchent jamais l'abstention, quel que soit le score
sémantique :
- une correspondance directe par numéro d'article (voir
  retriever.direct_article_lookup) est certaine par construction ;
- un article abrogé explicitement identifié doit être signalé comme tel,
  jamais traité comme une absence d'information.
"""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "indexing"))
from chroma_client import search as semantic_search  # noqa: E402

CONFIG_PATH = Path("config/config.yaml")


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_semantic_confidence(
    query: str, config: dict | None = None, query_embedding: list[float] | None = None
) -> float:
    """Retourne le meilleur score de similarité cosinus obtenu par la
    recherche sémantique pure pour cette question, indépendamment du
    résultat final de la fusion RRF utilisée pour composer le contexte
    envoyé au LLM.

    query_embedding : vecteur déjà calculé ailleurs (voir
    pipeline.answer_question, qui encode la question une seule fois et
    le réutilise ici plutôt que de rappeler bge-m3 une deuxième fois
    pour la même question)."""
    config = config or load_config()
    results = semantic_search(query, config, top_k=1, query_embedding=query_embedding)
    if not results:
        return 0.0
    return results[0]["score"]


def should_abstain(
    query: str,
    retrieved_results: list[dict],
    config: dict | None = None,
    query_embedding: list[float] | None = None,
) -> tuple[bool, float]:
    """Décide si le système doit s'abstenir plutôt que de générer une
    réponse. Retourne (abstention, score_confiance) — le score est
    toujours renvoyé, y compris quand abstention=False, pour
    transparence (BNF5) : l'interface peut l'afficher à l'utilisateur.
    """
    config = config or load_config()

    if retrieved_results and retrieved_results[0].get("match_direct"):
        return False, 1.0

    threshold = config["retrieval"]["confidence_threshold"]
    confidence = get_semantic_confidence(query, config, query_embedding=query_embedding)
    return confidence < threshold, confidence


if __name__ == "__main__":
    for query in [
        "Quelle est la durée de la période d'essai pour un cadre ?",
        "Quel est le prix moyen d'une baguette de pain à Casablanca ?",  # hors périmètre
    ]:
        abstain, score = should_abstain(query, [])
        print(f"Q: {query}\n  -> abstention={abstain}, confiance={score}\n")