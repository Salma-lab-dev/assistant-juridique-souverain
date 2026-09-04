"""
BF2 - Encodage des chunks avec bge-m3, en exploitant nativement ses
capacités dense (sémantique) ET sparse (lexical), via la bibliothèque
officielle FlagEmbedding.

Pourquoi ce choix plutôt que sentence-transformers + BM25 séparé ?
bge-m3 est spécifiquement entraîné pour produire, en un seul passage du
modèle, un vecteur dense ET une représentation lexicale creuse
(pondération par token, comparable dans l'esprit à BM25 mais apprise
plutôt que statistique). Combiner ces deux sorties natives donne une
recherche hybride plus cohérente que d'associer bge-m3 (dense) à un BM25
indépendant, entraîné sur une logique complètement différente.

Ce module isole tout ce qui touche au modèle, pour que le reste du
pipeline (chroma_client.py, retriever.py) n'ait jamais à savoir COMMENT
les vecteurs sont produits.
"""
import os

from dotenv import load_dotenv

# Charge automatiquement les variables définies dans .env (voir
# .env.example à la racine du projet), si ce fichier existe. Sans effet
# si absent : ne casse rien pour qui n'utilise pas de .env. Permet
# notamment de définir HF_TOKEN (supprime l'avertissement "unauthenticated
# requests" de Hugging Face, et accélère le téléchargement de bge-m3),
# sans jamais committer de secret dans le code (.env est dans .gitignore).
load_dotenv()

# Réduit le temps d'import de `transformers` (dépendance de FlagEmbedding),
# qui scanne par défaut TOUS ses modules internes au démarrage, y compris
# les intégrations TensorFlow et Flax qu'on n'utilise jamais ici (le
# projet tourne exclusivement sur PyTorch/CPU, cf. section 1.4.3). Ce
# scan est particulièrement lent sous Windows (souvent plusieurs
# dizaines de secondes, parfois plus avec un antivirus actif qui inspecte
# chaque fichier ouvert) : le désactiver pour les backends inutilisés
# coupe une bonne partie du travail. Doit être positionné AVANT le tout
# premier import de `transformers` pour avoir un effet.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import yaml
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

CONFIG_PATH = Path("config/config.yaml")

_model = None  # chargé une seule fois (singleton), le modèle est lourd


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_embedding_model(config: dict | None = None) -> BGEM3FlagModel:
    """Charge (une seule fois) et retourne le modèle bge-m3 natif.

    Comme pour le chargement précédent, on gère explicitement le cas
    d'une coupure réseau lors d'un contrôle des métadonnées côté Hugging
    Face, alors que le modèle est déjà présent en cache local : on
    bascule alors en mode hors-ligne pour n'utiliser que le cache,
    cohérent avec l'exigence de souveraineté numérique (BNF2).
    """
    global _model
    if _model is None:
        config = config or load_config()
        model_name = config["embedding"]["model_name"]
        print(f"Chargement de bge-m3 (mode natif dense+sparse) : '{model_name}' (peut prendre plusieurs minutes la première fois)...")
        try:
            # use_fp16=False : pas d'accélération GPU disponible (infra
            # CPU, cf. section 1.4.3 du document de conception).
            _model = BGEM3FlagModel(model_name, use_fp16=False)
        except Exception as e:
            print(
                f"Échec du chargement en ligne ({type(e).__name__}: {e}).\n"
                "Nouvelle tentative en mode hors-ligne, à partir du cache local uniquement..."
            )
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            _model = BGEM3FlagModel(model_name, use_fp16=False)
        print("Modèle bge-m3 chargé (dense + sparse).")
    return _model


def encode(
    texts: list[str], config: dict | None = None, batch_size: int | None = None
) -> tuple[list[list[float]], list[dict[str, float]]]:
    """Encode une liste de textes et retourne (vecteurs_denses,
    poids_lexicaux_sparse) en un seul passage du modèle.

    - vecteurs_denses : liste de vecteurs 1024-d normalisés, à indexer
      dans Chroma pour la recherche sémantique.
    - poids_lexicaux_sparse : liste de dictionnaires {token: poids},
      utilisés par la recherche lexicale native (voir
      src/rag_core/retriever.py -> sparse_search), en remplacement de
      BM25.
    """
    config = config or load_config()
    model = get_embedding_model(config)
    batch_size = batch_size or config["embedding"]["batch_size"]

    output = model.encode(
        texts,
        batch_size=batch_size,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    dense_vecs = output["dense_vecs"].tolist()
    sparse_weights = [
        {token: float(weight) for token, weight in doc_weights.items()}
        for doc_weights in output["lexical_weights"]
    ]
    return dense_vecs, sparse_weights


def embed_texts(texts: list[str], config: dict | None = None) -> list[list[float]]:
    """Version dense uniquement, pour l'encodage d'une requête de
    recherche sémantique seule (Chroma n'a besoin que du vecteur dense)."""
    dense_vecs, _ = encode(texts, config)
    return dense_vecs


def compute_lexical_score(
    query_weights: dict[str, float],
    doc_weights_list: list[dict[str, float]],
    config: dict | None = None,
) -> list[float]:
    """Calcule le score de correspondance lexicale (façon BM25, mais
    natif à bge-m3) entre une requête et une liste de documents, en un
    seul appel vectorisé."""
    model = get_embedding_model(config)
    scores_matrix = model.compute_lexical_matching_score([query_weights], doc_weights_list)
    return [float(s) for s in scores_matrix[0]]


if __name__ == "__main__":
    # Petit test manuel : encode 2 phrases et vérifie dense + sparse.
    config = load_config()
    dense, sparse = encode(
        [
            "Quelle est la durée légale du congé annuel payé ?",
            "L'employeur doit délivrer une carte de travail au salarié.",
        ],
        config,
    )
    print(f"{len(dense)} vecteurs denses, dimension = {len(dense[0])}")
    print(f"Poids lexicaux du 1er texte (extrait) : {dict(list(sparse[0].items())[:5])}")