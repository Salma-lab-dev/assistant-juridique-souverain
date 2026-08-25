"""
BF3 - Recherche hybride : combine la recherche sémantique (dense, via
Chroma) et la recherche lexicale (sparse, native à bge-m3), fusionnées
par Reciprocal Rank Fusion (RRF).

Pourquoi hybride ? La recherche sémantique seule peut manquer une
question qui contient un terme juridique exact ou un numéro d'article
("article 78"), car le sens global du vecteur peut "diluer" ce détail
précis. La recherche lexicale, à l'inverse, excelle sur les
correspondances exactes de mots mais ne comprend pas les reformulations
("combien de temps" vs "quelle durée"). La fusion des deux couvre les
deux cas.

Recherche lexicale : dense vs BM25 indépendant.
Une première version utilisait BM25 (rank_bm25) comme moteur lexical,
combiné au vecteur dense de bge-m3. Cette version utilise à la place la
représentation lexicale creuse (sparse) que bge-m3 produit nativement en
même temps que son vecteur dense (voir src/indexing/embedding.py ->
encode()). Comme les deux représentations proviennent du même modèle,
entraîné pour qu'elles se complètent, la recherche hybride obtenue est
plus cohérente qu'associer bge-m3 à un BM25 appris/statistique
indépendant.

Reciprocal Rank Fusion (RRF) : plutôt que de comparer des scores de
nature différente (similarité cosinus vs score lexical, non comparables
directement), RRF ne regarde que le RANG de chaque document dans chaque
classement, et cumule 1 / (k + rang). C'est simple, robuste, et n'exige
aucune calibration entre les deux échelles de score.
"""
import json
import re
import sys
from pathlib import Path

import yaml

# Réutilise la recherche sémantique et l'encodage déjà construits dans
# la couche d'indexation, sans dupliquer la logique Chroma/bge-m3.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "indexing"))
from chroma_client import search as semantic_search  # noqa: E402
from embedding import compute_lexical_score, encode  # noqa: E402

CONFIG_PATH = Path("config/config.yaml")

_sparse_weights_by_id: dict[str, dict[str, float]] | None = None
_sparse_corpus: list[dict] | None = None  # métadonnées alignées avec _sparse_weights_by_id
_full_corpus_by_article: dict[str, dict] | None = None  # {numero_article: chunk}, y compris abrogés

# Détecte une référence explicite à un article ("article 9", "l'article 78",
# insensible à la casse). On ne gère que les numéros purement numériques
# (les rares suffixes comme "256-1" existent dans d'autres codes mais pas
# dans le Code du travail — à étendre si le corpus s'élargit, cf. BNF6).
ARTICLE_REFERENCE_RE = re.compile(r"(?i)\barticle\s+(\d+)\b")


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_full_corpus_by_article(config: dict) -> dict[str, dict]:
    """Charge le corpus COMPLET (articles abrogés inclus) indexé par
    numéro d'article, pour permettre la récupération directe même d'un
    article abrogé — le système doit pouvoir répondre "cet article a été
    abrogé" plutôt que de rester silencieux si le citoyen le demande
    explicitement."""
    global _full_corpus_by_article
    if _full_corpus_by_article is None:
        chunks = {}
        with open(config["paths"]["corpus_jsonl"], encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    chunk = json.loads(line)
                    chunks[chunk["numero_article"]] = chunk
        _full_corpus_by_article = chunks
    return _full_corpus_by_article


def detect_article_references(query: str) -> list[str]:
    """Retourne les numéros d'article cités explicitement dans la
    question, dans l'ordre d'apparition, sans doublon."""
    return list(dict.fromkeys(ARTICLE_REFERENCE_RE.findall(query)))


def direct_article_lookup(query: str, config: dict | None = None) -> list[dict]:
    """Récupération directe et fiable à 100% des articles explicitement
    cités par leur numéro dans la question — plus fiable que d'espérer
    que la recherche hybride les retrouve : un article ne contient
    jamais son propre numéro dans son texte, donc la recherche lexicale
    échoue systématiquement sur ce cas, et le sémantique n'est pas non
    plus garanti de le classer premier.
    """
    config = config or load_config()
    numbers = detect_article_references(query)
    if not numbers:
        return []

    corpus_by_article = _load_full_corpus_by_article(config)
    results = []
    for number in numbers:
        chunk = corpus_by_article.get(number)
        if chunk is None:
            continue  # numéro cité qui ne correspond à aucun article du corpus
        results.append(
            {
                "id": chunk["id"],
                "texte": chunk["texte"],
                "numero_article": chunk["numero_article"],
                "code_source": chunk["code_source"],
                "reference_legale": chunk["reference_legale"],
                "livre": chunk["livre"],
                "titre": chunk["titre"],
                "chapitre": chunk["chapitre"],
                "section": chunk["section"],
                "page_source": chunk["page_source"],
                "abroge": chunk.get("abroge", False),
                "match_direct": True,
                # Score conventionnel maximal : ce n'est pas une estimation
                # de pertinence, c'est une correspondance certaine.
                "score_rrf": 1.0,
            }
        )
    return results


def _load_sparse_index(config: dict) -> tuple[dict[str, dict[str, float]], list[dict]]:
    """Charge (une seule fois, singleton) les poids lexicaux sparse
    persistés par l'indexation (voir chroma_client.index_corpus), ainsi
    que les métadonnées correspondantes, dans le même ordre."""
    global _sparse_weights_by_id, _sparse_corpus
    if _sparse_weights_by_id is None:
        weights_by_id = {}
        with open(config["paths"]["sparse_weights_jsonl"], encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entry = json.loads(line)
                    weights_by_id[entry["id"]] = entry["weights"]

        corpus_by_id = {}
        with open(config["paths"]["corpus_jsonl"], encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    chunk = json.loads(line)
                    corpus_by_id[chunk["id"]] = chunk

        _sparse_weights_by_id = weights_by_id
        _sparse_corpus = [corpus_by_id[doc_id] for doc_id in weights_by_id if doc_id in corpus_by_id]
    return _sparse_weights_by_id, _sparse_corpus


def sparse_search(
    query: str,
    config: dict | None = None,
    top_k: int = 20,
    query_weights: dict[str, float] | None = None,
) -> list[dict]:
    """Recherche lexicale pure, fondée sur les poids sparse natifs de
    bge-m3 (en remplacement de BM25). Retourne une liste ordonnée de
    chunks avec leur score lexical (non comparable au score sémantique
    — c'est justement pourquoi on fusionne par RANG et non par score).

    query_weights : poids sparse déjà calculés pour cette requête (voir
    hybrid_search, qui encode dense + sparse en un seul appel plutôt que
    d'appeler le modèle une deuxième fois ici)."""
    config = config or load_config()
    weights_by_id, corpus = _load_sparse_index(config)

    if query_weights is None:
        query_weights = encode([query], config)[1][0]
    doc_weights_list = [weights_by_id[c["id"]] for c in corpus]
    scores = compute_lexical_score(query_weights, doc_weights_list, config)

    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    results = []
    for i in ranked_indices:
        chunk = corpus[i]
        results.append(
            {
                "id": chunk["id"],
                "texte": chunk["texte"],
                "score_sparse": round(scores[i], 4),
                "numero_article": chunk["numero_article"],
                "code_source": chunk["code_source"],
                "reference_legale": chunk["reference_legale"],
                "livre": chunk["livre"],
                "titre": chunk["titre"],
                "chapitre": chunk["chapitre"],
                "section": chunk["section"],
                "page_source": chunk["page_source"],
            }
        )
    return results


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]], k: int = 60
) -> dict[str, float]:
    """RRF standard : score(doc) = somme sur les classements où il
    apparaît de 1 / (k + rang), rang étant 1-indexé.

    k=60 est la valeur communément utilisée dans la littérature (Cormack
    et al., 2009) ; elle amortit l'effet des rangs très bas sans qu'il
    soit nécessaire de la retuner pour ce projet.
    """
    fused_scores: dict[str, float] = {}
    for ranked_list in ranked_lists:
        for rank, doc_id in enumerate(ranked_list, start=1):
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return fused_scores


def hybrid_search(
    query: str,
    config: dict | None = None,
    top_k: int | None = None,
    candidate_pool: int = 20,
    query_embedding: list[float] | None = None,
    query_weights: dict[str, float] | None = None,
) -> list[dict]:
    """Recherche hybride complète (BF3) : dense + sparse (bge-m3
    natif), fusionnées par RRF, avec priorité au lookup direct par
    numéro d'article. C'est cette fonction que le cœur RAG
    (pipeline.py) doit appeler, jamais semantic_search() ou
    sparse_search() séparément.

    candidate_pool : nombre de candidats récupérés par CHAQUE moteur
    avant fusion (plus large que top_k final, pour laisser la fusion
    faire son travail sur un ensemble suffisamment riche).

    query_embedding / query_weights : si déjà calculés ailleurs (voir
    pipeline.answer_question), réutilisés tels quels plutôt que de
    rappeler bge-m3 pour la même question.
    """
    config = config or load_config()
    top_k = top_k or config["retrieval"]["top_k"]

    # 1. Correspondances directes par numéro d'article cité explicitement
    #    (voir direct_article_lookup) : toujours prioritaires, jamais
    #    concurrencées par un score de recherche.
    direct_results = direct_article_lookup(query, config)
    direct_ids = {r["id"] for r in direct_results}

    # Un seul encodage de la requête (dense + sparse en un seul passage
    # du modèle), réutilisé pour les deux recherches ci-dessous — sur un
    # jeu d'évaluation de plusieurs dizaines de questions, encoder
    # chaque question deux fois doublerait inutilement le temps total.
    if query_embedding is None or query_weights is None:
        query_dense, query_sparse = encode([query], config)
        query_embedding, query_weights = query_dense[0], query_sparse[0]

    semantic_results = semantic_search(query, config, top_k=candidate_pool, query_embedding=query_embedding)
    lexical_results = sparse_search(query, config, top_k=candidate_pool, query_weights=query_weights)

    semantic_ids = [r["id"] for r in semantic_results]
    lexical_ids = [r["id"] for r in lexical_results]
    fused_scores = reciprocal_rank_fusion([semantic_ids, lexical_ids])

    # Index rapide pour retrouver le détail (texte, métadonnées, scores
    # individuels) de chaque document par son id, quelle que soit sa
    # provenance (utile pour la transparence — BNF5 : on veut pouvoir
    # afficher le score sémantique ET le score lexical, pas seulement le
    # score fusionné qui n'a pas de sens humainement interprétable).
    details_by_id = {r["id"]: r for r in semantic_results}
    for r in lexical_results:
        details_by_id.setdefault(r["id"], r)
        if r["id"] in details_by_id:
            details_by_id[r["id"]]["score_sparse"] = r["score_sparse"]

    ranked_ids = sorted(fused_scores.keys(), key=lambda i: fused_scores[i], reverse=True)

    # 2. On complète avec les résultats de la recherche hybride, en
    #    évitant de répéter un article déjà remonté par le lookup direct.
    results = list(direct_results)
    for doc_id in ranked_ids:
        if doc_id in direct_ids:
            continue
        if len(results) >= top_k:
            break
        detail = details_by_id[doc_id]
        results.append(
            {
                **detail,
                "score_rrf": round(fused_scores[doc_id], 5),
            }
        )
    return results[:max(top_k, len(direct_results))]


if __name__ == "__main__":
    query = "Quelle est la durée de la période d'essai pour un cadre ?"
    print(f"Requête : {query}\n")
    for r in hybrid_search(query):
        sem = r.get("score", "—")
        sparse = r.get("score_sparse", "—")
        print(
            f"[Article {r['numero_article']}] RRF={r['score_rrf']} "
            f"(sémantique={sem}, sparse={sparse}) — {r['texte'][:80]}..."
        )