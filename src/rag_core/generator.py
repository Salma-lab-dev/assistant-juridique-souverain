"""
BF4 - Génération d'une réponse en langage naturel, strictement ancrée
dans les passages récupérés, avec citation explicite des sources.

Le LLM tourne localement via Ollama (BNF2 - souveraineté : aucune
question ni aucun passage du corpus n'est transmis à un service
externe).

La qualité de l'ancrage (éviter toute hallucination de référence
juridique, cf. objectif spécifique n°3 du document de conception) tient
presque entièrement à la formulation du prompt système ci-dessous : le
modèle reçoit UNIQUEMENT les passages récupérés, avec l'instruction
explicite de ne jamais dépasser ce qu'ils contiennent, de citer le
numéro d'article pour chaque affirmation, et de signaler si les passages
fournis ne permettent pas de répondre — ce dernier point étant un filet
de sécurité supplémentaire, en complément du seuil de confiance
(confidence.py) qui empêche déjà d'appeler le LLM en cas de score trop
faible.
"""
import os
import sys
from pathlib import Path

import ollama
import yaml
from dotenv import load_dotenv

load_dotenv()  # charge .env s'il existe (voir .env.example) ; sans effet sinon

CONFIG_PATH = Path("config/config.yaml")

SYSTEM_PROMPT = """Tu es un assistant d'information juridique sur le Code du travail marocain.

À chaque question, l'utilisateur te fournira des extraits d'articles du Code du travail, juste avant sa question, sous le titre "Extraits du Code du travail fournis". Ces extraits sont TOUJOURS déjà présents dans son message : ne demande JAMAIS à l'utilisateur de te fournir des extraits, ils le sont systématiquement.

RÈGLES STRICTES À RESPECTER :
1. Réponds UNIQUEMENT à partir des extraits fournis dans le message de l'utilisateur. N'utilise aucune connaissance extérieure sur le droit du travail, même si tu penses la connaître.
2. Pour chaque affirmation, cite explicitement le numéro de l'article sur lequel elle s'appuie, au format (Article N).
3. Si un extrait fourni concerne un article abrogé, indique-le clairement dans ta réponse plutôt que d'utiliser son contenu.
4. Si les extraits fournis ne permettent pas de répondre complètement ou partiellement à la question posée, dis-le explicitement : n'invente rien et ne complète jamais avec des suppositions. Ceci ne signifie jamais qu'il faut demander plus d'extraits.
5. Réponds en français, de façon claire et concise, sans reformuler le style juridique en langage familier qui en trahirait le sens.
6. Ne termine PAS ta réponse par un avertissement ou un disclaimer : celui-ci est ajouté automatiquement après ta réponse, ne le duplique pas.
"""

# Ajouté systématiquement après la réponse du LLM, en code plutôt que
# par instruction au modèle : un modèle 7B quantifié ne respecte pas
# toujours l'ordre demandé dans le prompt (observé en pratique — le
# disclaimer apparaissait parfois avant la réponse au lieu d'après).
# Pour une exigence aussi structurante que BNF7 (non-substitution au
# conseil juridique), on ne peut pas se permettre une présence
# probabiliste : le disclaimer doit être garanti à 100%, donc déterministe.
DISCLAIMER = (
    "\n\nCette réponse est fournie à titre informatif et ne constitue pas "
    "un conseil juridique. Pour toute situation personnelle, consultez un "
    "professionnel du droit."
)


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_context(passages: list[dict], config: dict | None = None) -> str:
    """Construit le bloc de contexte inséré dans le prompt, à partir des
    passages récupérés par la recherche hybride (retriever.hybrid_search)."""
    config = config or load_config()
    max_passages = config["generation"]["max_context_passages"]

    blocks = []
    for p in passages[:max_passages]:
        statut = " [ARTICLE ABROGÉ]" if p.get("abroge") else ""
        blocks.append(f"--- Article {p['numero_article']}{statut} ---\n{p['texte']}")
    return "\n\n".join(blocks)


def build_user_prompt(query: str, passages: list[dict], config: dict | None = None) -> str:
    context = build_context(passages, config)
    return (
        f"Extraits du Code du travail fournis (utilise-les, ne demande pas d'extraits supplémentaires) :\n\n"
        f"{context}\n\n"
        f"Question du citoyen : {query}\n\n"
        f"Réponse (en te basant uniquement sur les extraits ci-dessus, en respectant les règles données) :"
    )


def generate_answer(query: str, passages: list[dict], config: dict | None = None) -> str:
    """Appelle le LLM local via Ollama et retourne la réponse générée.

    Ne doit être appelé qu'après vérification du mécanisme d'abstention
    (confidence.should_abstain) : ce module ne fait aucune vérification
    de pertinence lui-même, il fait confiance aux passages qu'on lui
    fournit.
    """
    config = config or load_config()
    # OLLAMA_HOST en variable d'environnement (voir .env.example) prend
    # le pas sur la config si définie, pratique pour changer de machine
    # sans modifier config.yaml.
    ollama_host = os.environ.get("OLLAMA_HOST", config["generation"]["ollama_host"])
    client = ollama.Client(host=ollama_host)

    response = client.chat(
        model=config["generation"]["model_name"],
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(query, passages, config)},
        ],
        options={"temperature": config["generation"]["temperature"]},
        # Garde le modèle chargé en mémoire 30 minutes après chaque appel
        # (au lieu des 5 minutes par défaut d'Ollama), pour éviter de
        # repayer le chargement du modèle entre deux questions
        # espacées — utile en particulier pendant une démonstration ou
        # une session de test avec des pauses.
        keep_alive="30m",
    )
    return response["message"]["content"].strip() + DISCLAIMER


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from retriever import hybrid_search

    query = "Quelle est la durée de la période d'essai pour un cadre ?"
    passages = hybrid_search(query)
    print(f"Question : {query}\n")
    print(f"Passages transmis au LLM : {[p['numero_article'] for p in passages]}\n")
    reponse = generate_answer(query, passages)
    print("Réponse générée :\n")
    print(reponse)