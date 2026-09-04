"""
Orchestration retriever + confidence + generator (BF3 + BF4).

C'est le point d'entrée unique du cœur RAG : ni l'interface (BF6) ni le
moteur d'évaluation (BF5) ne doivent appeler retriever/confidence/
generator séparément — ils appellent uniquement answer_question(), pour
garantir que le mécanisme d'abstention est toujours respecté et que le
comportement du système est identique quel que soit l'appelant.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "indexing"))
import yaml

from confidence import should_abstain
from embedding import encode
from generator import generate_answer
from retriever import hybrid_search
from translator import detect_non_french, translate, translate_response_to_arabic

CONFIG_PATH = Path("config/config.yaml")

MESSAGE_ABSTENTION = (
    "Je ne dispose pas, dans le Code du travail, d'un passage suffisamment "
    "pertinent pour répondre à cette question avec un niveau de confiance "
    "satisfaisant. Je préfère m'abstenir plutôt que de risquer de vous "
    "donner une information erronée. N'hésitez pas à reformuler votre "
    "question, ou à consulter un professionnel du droit."
)

MESSAGE_SALUTATION = (
    "Bonjour ! Je suis un assistant d'information sur le Code du travail "
    "marocain. Posez-moi une question sur le droit du travail — par "
    "exemple sur la période d'essai, le licenciement ou les congés — et "
    "je vous répondrai en citant les articles concernés."
)

# Ne capture QUE les messages qui sont une salutation seule (à quelques
# mots de politesse près), jamais une vraie question qui commencerait
# par une salutation ("Bonjour, quelle est la durée..." doit continuer
# vers la recherche normale, pas s'arrêter ici). Volontairement
# restrictif : mieux vaut laisser passer une salutation vers la
# recherche (elle s'abstiendra proprement) que bloquer à tort une vraie
# question qui contiendrait un mot de politesse.
SALUTATION_RE = re.compile(
    r"^\s*(bonjour|bonsoir|salut|coucou|hello|hi|merci|au revoir)\s*[!.,]*\s*$",
    re.IGNORECASE,
)


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def answer_question(query: str, config: dict | None = None, verbose: bool = False) -> dict:
    """Point d'entrée unique du cœur RAG.

    verbose : affiche l'étape en cours (recherche / génération) sur la
    sortie standard, sans retour à la ligne. Utile en ligne de commande
    (run_evaluation.py) pour ne jamais laisser l'utilisateur plusieurs
    dizaines de secondes sans aucun signe de progression — silencieux
    par défaut pour ne pas polluer les logs d'une interface graphique.

    Retourne un dictionnaire structuré, directement exploitable par
    l'interface (BF6) et le moteur d'évaluation (BF5) :
    {
        "reponse": str,
        "abstention": bool,
        "confiance": float,
        "sources": list[dict],   # passages effectivement utilisés (vide si abstention)
    }
    """
    config = config or load_config()

    # BF7 : couche de normalisation linguistique. Zéro coût si la
    # question est déjà en français (cas normal, aucun appel LLM
    # supplémentaire) ; sinon, traduit vers le français pour comprendre
    # et rechercher, jamais pour faire autorité (voir translator.py).
    multilingual_cfg = config.get("multilingual", {})
    question_originale = query
    a_ete_traduite = False
    if multilingual_cfg.get("enabled", False) and detect_non_french(query):
        if verbose:
            print("[traduction…]", end=" ", flush=True)
        query = translate(query, "arabe", "français", config)
        a_ete_traduite = True

    if SALUTATION_RE.match(query):
        if verbose:
            print("[salutation]", end=" ", flush=True)
        reponse = MESSAGE_SALUTATION
        resultat = {
            "reponse": reponse,
            "abstention": False,
            "confiance": 1.0,
            "sources": [],
        }
        if a_ete_traduite:
            resultat["question_originale"] = question_originale
            resultat["question_traduite"] = query
            resultat["reponse_traduite"] = translate_response_to_arabic(reponse, config)
        return resultat

    # Un seul encodage de la question pour TOUTE la suite du pipeline
    # (recherche hybride + vérification de confiance), plutôt que de
    # rappeler bge-m3 séparément à chaque étape — sur un jeu
    # d'évaluation de plusieurs dizaines de questions, chaque appel
    # évité compte.
    if verbose:
        print("[encodage…]", end=" ", flush=True)
    query_dense, query_sparse = encode([query], config)
    query_embedding, query_weights = query_dense[0], query_sparse[0]

    if verbose:
        print("[recherche…]", end=" ", flush=True)
    reranking_cfg = config.get("reranking", {})
    # Si le reranking est activé, on demande davantage de candidats à la
    # recherche hybride (candidate_pool) pour lui laisser une vraie
    # marge de reclassement, plutôt que de reranker seulement les 5
    # déjà retenus.
    search_top_k = reranking_cfg.get("candidate_pool") if reranking_cfg.get("enabled") else None
    passages = hybrid_search(
        query, config, top_k=search_top_k, query_embedding=query_embedding, query_weights=query_weights
    )

    if reranking_cfg.get("enabled"):
        if verbose:
            print("[reranking…]", end=" ", flush=True)
        from reranker import rerank  # import différé : ne charge le modèle de reranking que si activé

        passages = rerank(query, passages, config)

    abstention, confiance = should_abstain(query, passages, config, query_embedding=query_embedding)

    if abstention:
        if verbose:
            print("[abstention]", end=" ", flush=True)
        resultat = {
            "reponse": MESSAGE_ABSTENTION,
            "abstention": True,
            "confiance": confiance,
            "sources": [],
        }
        if a_ete_traduite:
            resultat["question_originale"] = question_originale
            resultat["question_traduite"] = query
            resultat["reponse_traduite"] = translate_response_to_arabic(MESSAGE_ABSTENTION, config)
        return resultat

    if verbose:
        print("[génération LLM…]", end=" ", flush=True)
    reponse = generate_answer(query, passages, config)
    resultat = {
        "reponse": reponse,
        "abstention": False,
        "confiance": confiance,
        "sources": passages,
    }
    if a_ete_traduite:
        if verbose:
            print("[traduction réponse…]", end=" ", flush=True)
        resultat["question_originale"] = question_originale
        resultat["question_traduite"] = query
        resultat["reponse_traduite"] = translate_response_to_arabic(reponse, config)
    return resultat


if __name__ == "__main__":
    for query in [
        "Quelle est la durée de la période d'essai pour un cadre ?",
        "Que dit l'article 256 ?",  # article abrogé
        "Quel est le prix moyen d'une baguette de pain ?",  # hors périmètre -> abstention attendue
    ]:
        print(f"{'='*70}\nQ: {query}")
        result = answer_question(query)
        print(f"Abstention: {result['abstention']} | Confiance: {result['confiance']}")
        print(f"Réponse: {result['reponse']}")
        if result["sources"]:
            print(f"Sources: {[s['numero_article'] for s in result['sources']]}")
        print()