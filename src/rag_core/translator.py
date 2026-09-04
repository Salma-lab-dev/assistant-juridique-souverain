"""
BF7 (extension optionnelle) - Couche de normalisation linguistique
permettant de comprendre une question posée en arabe ou en darija
transcrite en alphabet arabe, via une langue pivot (le français), sans
que la traduction ne fasse jamais autorité sur le fond.

Règle directrice (issue de l'offre de stage) : on traduit pour
comprendre et pour rechercher, jamais pour faire autorité. Le texte de
loi original, en français, reste l'unique source de vérité. La
traduction n'est qu'une aide à l'accessibilité pour le citoyen, jamais
un substitut juridique : la réponse en français, ancrée dans les
articles cités, prévaut toujours sur sa traduction.

Choix d'implémentation : la traduction est réalisée par le LLM local
déjà utilisé pour la génération (Mistral, via Ollama), plutôt que par
un modèle de traduction dédié supplémentaire. Charger un quatrième
modèle en mémoire (après bge-m3, le LLM de génération, et le reranker
optionnel) aurait posé les mêmes risques de saturation mémoire
rencontrés en pratique lors du développement (voir README, section
Dépannage), pour un gain incertain sur un modèle généraliste déjà
correct en traduction.

Limite assumée : la détection de langue est volontairement simple
(présence de caractères arabes), donc ne couvre PAS la darija écrite en
alphabet latin ("arabizi", par exemple "3lach ma3andich al7a9"), qui
nécessiterait un classifieur de langue dédié, hors du périmètre de
cette exploration. Cette limite est documentée plutôt que masquée.
"""
import re
from pathlib import Path

import ollama
import yaml

CONFIG_PATH = Path("config/config.yaml")

# Couvre les blocs Unicode arabe et supplément arabe : suffisant pour
# détecter du texte écrit en alphabet arabe, que ce soit de l'arabe
# standard ou de la darija transcrite avec ce même alphabet.
ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")

DISCLAIMER_TRADUCTION = (
    "\n\n[Traduction automatique depuis le français, fournie pour "
    "faciliter la lecture. Seule la réponse en français ci-dessus, "
    "ancrée dans le texte officiel du Code du travail, fait foi.]"
)


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def detect_non_french(text: str) -> bool:
    """Heuristique simple : la présence de caractères en alphabet arabe
    suffit à déclencher la traduction. Ne détecte pas la darija transcrite
    en alphabet latin (limite documentée ci-dessus)."""
    return bool(ARABIC_SCRIPT_RE.search(text))


def translate(text: str, source_language: str, target_language: str, config: dict | None = None) -> str:
    """Traduit un texte via le LLM local. Utilisé à la fois pour
    traduire la question entrante vers le français (compréhension et
    recherche) et pour traduire la réponse générée vers la langue
    d'origine (accessibilité, jamais autorité)."""
    config = config or load_config()
    client = ollama.Client(host=config["generation"]["ollama_host"])
    prompt = (
        f"Traduis fidèlement le texte suivant, écrit en {source_language}, vers le {target_language}. "
        "Ne traduis que le sens, sans l'interpréter ni le commenter. "
        "Réponds UNIQUEMENT avec la traduction, sans aucun texte additionnel.\n\n"
        f"Texte à traduire :\n{text}"
    )
    response = client.chat(
        model=config["generation"]["model_name"],
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},
        keep_alive="30m",
    )
    return response["message"]["content"].strip()


def translate_query_to_french(query: str, config: dict | None = None) -> tuple[str, bool]:
    """Retourne (question_en_français, a_été_traduite). Si la question
    est déjà en français (ou non détectée comme arabe), la retourne
    inchangée sans appel au LLM."""
    if not detect_non_french(query):
        return query, False
    config = config or load_config()
    traduite = translate(query, "arabe", "français", config)
    return traduite, True


def translate_response_to_arabic(reponse_francaise: str, config: dict | None = None) -> str:
    """Traduit la réponse française vers l'arabe, avec un rappel
    explicite que seule la version française fait autorité."""
    config = config or load_config()
    traduite = translate(reponse_francaise, "français", "arabe", config)
    return traduite + DISCLAIMER_TRADUCTION