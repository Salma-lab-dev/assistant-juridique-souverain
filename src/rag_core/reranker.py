"""
Extension optionnelle de BF3 - Reranking par cross-encodeur des
passages retournés par la recherche hybride, avant leur transmission au
LLM.

Pourquoi une étape en plus après la fusion RRF ? RRF combine des RANGS,
pas un jugement fin de pertinence de chaque passage à LA question
précise posée. Un cross-encodeur lit la question ET le passage
ENSEMBLE (contrairement à bge-m3, qui les encode séparément puis
compare des vecteurs) : il capture des nuances qu'un bi-encodeur rate,
au prix d'un calcul plus coûteux — d'où son usage seulement sur les
quelques candidats déjà présélectionnés par la recherche hybride,
jamais sur tout le corpus.

Cette extension était identifiée comme perspective d'amélioration dans
le document de conception (section 1.6.6), à n'ajouter que "si
l'évaluation en Phase 3 montre un gain mesurable sur la pertinence des
passages récupérés". C'est désormais le cas : l'évaluation sur 50
questions montre 82,6% de précision des citations, laissant une marge
de progression que le reranking vise à combler.

IMPORTANT : ce module charge un DEUXIÈME modèle en mémoire (en plus de
bge-m3 et du LLM Ollama), ce qui augmente la consommation de RAM.
Désactivé par défaut (config.yaml -> reranking.enabled: false) pour ne
pas risquer de solliciter davantage une machine déjà proche de ses
limites (cf. BNF3 - performance). À activer seulement après vérification
que la machine dispose de marge suffisante.
"""
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

from pathlib import Path

import yaml
from FlagEmbedding import FlagReranker

CONFIG_PATH = Path("config/config.yaml")
_reranker = None


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_reranker(config: dict | None = None) -> FlagReranker:
    global _reranker
    if _reranker is None:
        config = config or load_config()
        model_name = config["reranking"]["model_name"]
        print(f"Chargement du reranker '{model_name}' (peut prendre plusieurs minutes la première fois)...")
        try:
            _reranker = FlagReranker(model_name, use_fp16=False, normalize=True)
        except Exception as e:
            print(
                f"Échec du chargement en ligne ({type(e).__name__}: {e}).\n"
                "Nouvelle tentative en mode hors-ligne, à partir du cache local uniquement..."
            )
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            _reranker = FlagReranker(model_name, use_fp16=False, normalize=True)
        print("Reranker chargé.")
    return _reranker


def rerank(
    query: str, passages: list[dict], config: dict | None = None, top_k: int | None = None
) -> list[dict]:
    """Réordonne les passages par pertinence fine (cross-encodeur),
    puis tronque à top_k.

    Les correspondances directes par numéro d'article (match_direct)
    restent TOUJOURS en tête, jamais reclassées : leur certitude ne
    dépend d'aucun score de pertinence, un reranking ne doit jamais les
    redescendre dans le classement.
    """
    config = config or load_config()
    top_k = top_k or config["reranking"]["final_top_k"]

    direct = [p for p in passages if p.get("match_direct")]
    autres = [p for p in passages if not p.get("match_direct")]

    if not autres:
        return passages[:top_k]

    reranker = get_reranker(config)
    pairs = [(query, p["texte"]) for p in autres]
    scores = reranker.compute_score(pairs)
    if isinstance(scores, float):
        scores = [scores]

    for p, score in zip(autres, scores):
        p["score_rerank"] = round(float(score), 4)

    autres_tries = sorted(autres, key=lambda p: p["score_rerank"], reverse=True)
    return (direct + autres_tries)[:top_k]


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from retriever import hybrid_search

    query = "Quelle est la durée de la période d'essai pour un cadre ?"
    config = load_config()
    candidats = hybrid_search(query, config, top_k=config["reranking"]["candidate_pool"])

    print("Avant reranking :")
    for p in candidats:
        print(f"  Article {p['numero_article']} — score_rrf={p.get('score_rrf')}")

    reclasses = rerank(query, candidats, config)
    print("\nAprès reranking :")
    for p in reclasses:
        print(f"  Article {p['numero_article']} — score_rerank={p.get('score_rerank')}")