"""
BF2 - Indexation des chunks dans la base vectorielle Chroma.
BF3 (partie recherche sémantique) - fonction search().

Chroma est une base embarquée (aucun serveur à lancer) : elle persiste
directement sur disque dans le dossier défini par
config.yaml -> paths.chroma_persist_dir (BNF2 - souveraineté : tout reste
local).
"""
import json
from pathlib import Path

import chromadb
import yaml

from embedding import embed_texts, encode, load_config

CONFIG_PATH = Path("config/config.yaml")


def get_collection(config: dict | None = None):
    config = config or load_config()
    client = chromadb.PersistentClient(path=config["paths"]["chroma_persist_dir"])
    collection = client.get_or_create_collection(
        name=config["chroma"]["collection_name"],
        metadata={"hnsw:space": config["chroma"]["distance_metric"]},
    )
    return collection


def load_corpus(config: dict | None = None) -> list[dict]:
    config = config or load_config()
    chunks = []
    with open(config["paths"]["corpus_jsonl"], encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def index_corpus(config: dict | None = None):
    """Encode tous les chunks du corpus et les indexe dans Chroma.

    On exclut les articles marqués comme abrogés de l'indexation
    sémantique : leur "texte" est un message générique ("Article
    abrogé..."), qui ne doit jamais remonter comme réponse pertinente à
    une question de fond. Ils restent dans corpus.jsonl pour la
    traçabilité, simplement non indexés.
    """
    config = config or load_config()
    chunks = load_corpus(config)
    chunks_to_index = [c for c in chunks if not c.get("abroge", False)]
    skipped = len(chunks) - len(chunks_to_index)

    print(f"{len(chunks_to_index)} chunks à indexer ({skipped} article(s) abrogé(s) ignoré(s))")

    ids = [c["id"] for c in chunks_to_index]
    documents = [c["texte"] for c in chunks_to_index]
    metadatas = [
        {
            "numero_article": c["numero_article"],
            "code_source": c["code_source"],
            "reference_legale": c["reference_legale"],
            "livre": c["livre"] or "",
            "titre": c["titre"] or "",
            "chapitre": c["chapitre"] or "",
            "section": c["section"] or "",
            "page_source": c["page_source"],
        }
        for c in chunks_to_index
    ]

    embeddings, sparse_weights = encode(documents, config)

    collection = get_collection(config)
    batch_size = config["embedding"]["batch_size"]
    for i in range(0, len(ids), batch_size):
        collection.upsert(
            ids=ids[i : i + batch_size],
            documents=documents[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )

    # Persistance des poids lexicaux (sparse) : Chroma ne sait indexer
    # que des vecteurs denses, donc la représentation sparse native de
    # bge-m3 (utilisée par la recherche lexicale, en remplacement de
    # BM25 — voir src/rag_core/retriever.py) est stockée à part, dans un
    # fichier JSONL simple et versionnable (cohérent avec BNF4).
    sparse_path = Path(config["paths"]["sparse_weights_jsonl"])
    sparse_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sparse_path, "w", encoding="utf-8") as f:
        for doc_id, weights in zip(ids, sparse_weights):
            f.write(json.dumps({"id": doc_id, "weights": weights}, ensure_ascii=False) + "\n")

    print(f"Indexation terminée. Collection '{config['chroma']['collection_name']}' : {collection.count()} documents.")
    print(f"Poids lexicaux sparse persistés -> {sparse_path}")


def search(
    query: str,
    config: dict | None = None,
    top_k: int | None = None,
    query_embedding: list[float] | None = None,
) -> list[dict]:
    """Recherche sémantique pure (BF3, avant fusion RRF avec la
    recherche lexicale sparse — voir src/rag_core/retriever.py).

    query_embedding : si déjà calculé ailleurs (par exemple par
    hybrid_search, qui a aussi besoin de la représentation sparse de la
    même requête), on le réutilise plutôt que de rappeler le modèle une
    seconde fois pour la même question — un encodage bge-m3 n'est pas
    gratuit, et le répéter à chaque question multiplie inutilement le
    temps total d'une évaluation sur un grand jeu de questions.

    Retourne une liste de résultats avec leur score de similarité
    (converti en score de similarité cosinus 0-1, où 1 = identique),
    utilisé ensuite par le mécanisme de seuil de confiance (BF4).
    """
    config = config or load_config()
    top_k = top_k or config["retrieval"]["top_k"]
    collection = get_collection(config)

    if query_embedding is None:
        query_embedding = embed_texts([query], config)[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    output = []
    for doc, meta, distance, doc_id in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
        results["ids"][0],
    ):
        # Chroma renvoie une distance cosinus (0 = identique) ; on la
        # convertit en score de similarité (1 = identique) pour que le
        # seuil de confiance dans config.yaml soit intuitif à régler.
        similarity = 1 - distance
        output.append(
            {
                "id": doc_id,
                "texte": doc,
                "score": round(similarity, 4),
                **meta,
            }
        )
    return output


if __name__ == "__main__":
    index_corpus()

    # Petit test manuel de recherche après indexation
    print("\n--- Test de recherche ---")
    results = search("Quelle est la durée de la période d'essai pour un cadre ?")
    for r in results:
        print(f"[Article {r['numero_article']}] score={r['score']} — {r['texte'][:100]}...")