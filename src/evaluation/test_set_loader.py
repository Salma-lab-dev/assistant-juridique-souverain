"""
BF5 - Chargement du jeu de questions-réponses de référence.

Format attendu (JSONL), un enregistrement par question :
{
    "id": str,
    "question": str,
    "type": "reponse" | "abstention" | "article_abroge",
    "articles_attendus": list[str],   # numéros d'article attendus en source
    "reponse_attendue_resume": str,   # résumé de la réponse correcte (repère humain)
    "difficulte": "facile" | "moyenne" | "difficile"
}

Le type de question conditionne le comportement attendu du système :
- "reponse" : le système doit répondre, sans s'abstenir, en citant au
  moins un des articles attendus ;
- "abstention" : le système doit s'abstenir (question hors périmètre) ;
- "article_abroge" : le système doit répondre en signalant explicitement
  que l'article est abrogé, sans s'abstenir ni inventer un contenu.
"""
import json
from pathlib import Path

DEFAULT_PATH = Path("data/eval/questions_reference.jsonl")


def load_test_set(path: Path | None = None) -> list[dict]:
    """Lit le fichier au format JSONL (un objet JSON par ligne).

    Utilise json.JSONDecoder().raw_decode() plutôt qu'un simple
    json.loads() par ligne : cela permet de récupérer correctement le
    fichier même si deux objets se sont retrouvés collés sur une même
    ligne sans retour à la ligne entre eux (cas rencontré en pratique
    après une fusion de gabarit sur un fichier ne se terminant pas par
    un saut de ligne — voir merge_question_template.py, corrigé pour ne
    plus reproduire ce cas, mais un fichier déjà abîmé reste lisible
    grâce à cette robustesse supplémentaire).
    """
    path = path or DEFAULT_PATH
    with open(path, encoding="utf-8") as f:
        content = f.read()

    decoder = json.JSONDecoder()
    questions = []
    idx = 0
    n = len(content)
    while idx < n:
        while idx < n and content[idx] in " \t\r\n":
            idx += 1
        if idx >= n:
            break
        try:
            obj, end_idx = decoder.raw_decode(content, idx)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Impossible de parser {path} à la position {idx} "
                f"(vers la question n°{len(questions) + 1}) : {e}. "
                "Vérifie qu'aucune ligne n'a été corrompue par une édition manuelle."
            ) from e
        questions.append(obj)
        idx = end_idx
    return questions


if __name__ == "__main__":
    questions = load_test_set()
    print(f"{len(questions)} questions chargées.")
    from collections import Counter

    print("Répartition par type :", Counter(q["type"] for q in questions))
    print("Répartition par difficulté :", Counter(q["difficulte"] for q in questions))