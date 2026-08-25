"""
BF5 - Génère un gabarit CSV à compléter pour étoffer le jeu de
questions-réponses de référence jusqu'à ~50 questions.

Plutôt que de fabriquer des questions sur des articles dont le texte
réel n'a pas été vérifié (ce qui fausserait le "gold standard" de
l'évaluation), ce script échantillonne des articles du VRAI corpus,
affiche leur texte réel, et laisse le champ "question" vide pour être
rempli par l'administrateur/le spécialiste juridique (rôles définis
dans le diagramme de cas d'utilisation) — rapide, puisque le texte
source est directement sous les yeux au moment de rédiger la question.

Usage :
    python src/evaluation/generate_question_template.py --n 20
"""
import argparse
import csv
import json
import random
from pathlib import Path

CORPUS_PATH = Path("data/processed/corpus.jsonl")
QUESTIONS_PATH = Path("data/eval/questions_reference.jsonl")
OUTPUT_PATH = Path("data/eval/gabarit_questions_a_completer.csv")

SEED = 42  # fixe, pour un échantillonnage reproductible (BNF4)


def load_corpus() -> list[dict]:
    chunks = []
    with open(CORPUS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def load_already_used_articles() -> set[str]:
    """Numéros d'article déjà couverts par une question existante, à ne
    pas rééchantillonner."""
    used = set()
    if QUESTIONS_PATH.exists():
        with open(QUESTIONS_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    q = json.loads(line)
                    used.update(q.get("articles_attendus", []))
    return used


def sample_articles(n: int) -> list[dict]:
    corpus = load_corpus()
    used = load_already_used_articles()

    # On exclut les articles abrogés (une réponse ne peut pas être
    # évaluée normalement dessus, cf. type "article_abroge" déjà couvert
    # manuellement) et les articles déjà utilisés.
    disponibles = [c for c in corpus if not c.get("abroge", False) and c["numero_article"] not in used]

    random.seed(SEED)
    n = min(n, len(disponibles))
    return random.sample(disponibles, n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20, help="Nombre d'articles à échantillonner")
    args = parser.parse_args()

    echantillon = sample_articles(args.n)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["numero_article", "extrait_texte", "question", "type", "difficulte"])
        for chunk in echantillon:
            extrait = chunk["texte"][:300].replace("\n", " ")
            writer.writerow([chunk["numero_article"], extrait, "", "reponse", "moyenne"])

    print(f"{len(echantillon)} articles échantillonnés -> {OUTPUT_PATH}")
    print(
        "\nOuvre ce fichier (Excel, LibreOffice, ou un éditeur de texte), lis l'extrait de "
        "chaque article, et écris une question dans la colonne 'question' (laisse la ligne "
        "vide pour l'ignorer). Ajuste 'type' ('reponse' ou 'article_abroge') et 'difficulte' "
        "('facile'/'moyenne'/'difficile') si besoin.\n"
        "Une fois complété, lance : python src/evaluation/merge_question_template.py"
    )


if __name__ == "__main__":
    main()