"""
BF5 - Génère automatiquement des PROPOSITIONS de questions à partir
d'articles réels échantillonnés dans le corpus, en utilisant le LLM
local déjà disponible (Ollama).

Objectif : remplacer la rédaction manuelle de ~20 questions par une
simple relecture/correction, beaucoup plus rapide. Le contenu source
(le texte de l'article) reste toujours réel et vérifié — c'est
uniquement la FORMULATION de la question qui est proposée par le LLM,
jamais la réponse attendue (qui reste "à vérifier dans le texte de
l'article", comme pour le gabarit manuel).

⚠️ IMPORTANT : les questions générées doivent être relues avant d'être
utilisées comme jeu de référence — un LLM 7B quantifié peut mal
comprendre un article ou poser une question qui n'y correspond pas
vraiment. Ce script accélère la rédaction, il ne remplace pas la
validation humaine (cf. rôle "Spécialiste juridique" du diagramme de
cas d'utilisation).

Usage :
    python src/evaluation/auto_generate_questions.py --n 20
"""
import argparse
import csv
import sys
from pathlib import Path

import ollama
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_question_template import sample_articles  # noqa: E402

CONFIG_PATH = Path("config/config.yaml")
OUTPUT_PATH = Path("data/eval/gabarit_questions_a_completer.csv")

PROMPT_TEMPLATE = """Voici un extrait d'un article du Code du travail marocain :

\"\"\"{texte}\"\"\"

Rédige UNE SEULE question, en français, qu'un citoyen marocain pourrait poser et à laquelle cet extrait répond directement et complètement. La question doit être naturelle, courte, et ne doit jamais mentionner le numéro de l'article.

Réponds uniquement avec la question, sans guillemets, sans numérotation, sans aucun texte additionnel."""


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_question_for_article(texte: str, config: dict) -> str:
    client = ollama.Client(host=config["generation"]["ollama_host"])
    response = client.chat(
        model=config["generation"]["model_name"],
        messages=[{"role": "user", "content": PROMPT_TEMPLATE.format(texte=texte[:800])}],
        options={"temperature": 0.3},
    )
    return response["message"]["content"].strip().strip('"').strip("«»")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20, help="Nombre d'articles à échantillonner")
    args = parser.parse_args()

    config = load_config()
    articles = sample_articles(args.n)

    print(f"Génération de {len(articles)} questions candidates via le LLM local...\n")
    rows = []
    for i, chunk in enumerate(articles, start=1):
        print(f"[{i}/{len(articles)}] Article {chunk['numero_article']}...", end=" ")
        try:
            question = generate_question_for_article(chunk["texte"], config)
            print("OK")
        except Exception as e:
            print(f"échec ({type(e).__name__}) -> ligne laissée vide pour rédaction manuelle")
            question = ""
        extrait = chunk["texte"][:300].replace("\n", " ")
        rows.append([chunk["numero_article"], extrait, question, "reponse", "moyenne"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["numero_article", "extrait_texte", "question", "type", "difficulte"])
        writer.writerows(rows)

    print(f"\n{len(rows)} lignes générées -> {OUTPUT_PATH}")
    print(
        "\n⚠ RELIS chaque question avant de fusionner : supprime ou corrige celles qui te "
        "semblent mal formulées ou décorrélées de l'extrait. Puis lance :\n"
        "python src/evaluation/merge_question_template.py"
    )


if __name__ == "__main__":
    main()