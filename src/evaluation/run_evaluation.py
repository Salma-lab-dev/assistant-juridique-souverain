"""
BF5 - Exécution du protocole d'évaluation : soumet chaque question du
jeu de référence au pipeline RAG complet (recherche + abstention +
génération), compare le comportement observé au comportement attendu,
et produit un rapport de métriques.

Chaque appel au LLM local (Ollama) prend plusieurs secondes à plusieurs
dizaines de secondes sur une infrastructure CPU. Sur un jeu de ~50
questions, l'exécution complète peut donc prendre 15 à 45 minutes selon
la machine — c'est un compromis assumé de la souveraineté numérique
(BNF2 : tout tourne en local, sans API externe rapide). Ce script :
- sauvegarde le résultat après CHAQUE question (jamais tout reperdu en
  cas d'interruption) ;
- affiche une estimation du temps restant ;
- permet de reprendre une évaluation interrompue (--resume) ou de
  tester rapidement sur un sous-ensemble (--limit).

Usage :
    python src/evaluation/run_evaluation.py                # tout le jeu
    python src/evaluation/run_evaluation.py --limit 5       # test rapide
    python src/evaluation/run_evaluation.py --resume         # reprendre
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rag_core"))

from metrics import compute_metrics, extract_cited_articles, print_metrics_report  # noqa: E402
from pipeline import answer_question  # noqa: E402
from test_set_loader import load_test_set  # noqa: E402

RESULTS_PATH = Path("data/eval/resultats_evaluation.jsonl")
METRICS_PATH = Path("data/eval/rapport_metriques.json")


def evaluate_question(question: dict) -> dict:
    result = answer_question(question["question"], verbose=True)

    return {
        "id": question["id"],
        "question": question["question"],
        "type": question["type"],
        "difficulte": question["difficulte"],
        "articles_attendus": question["articles_attendus"],
        "reponse_attendue_resume": question["reponse_attendue_resume"],
        "reponse_systeme": result["reponse"],
        "abstention_systeme": result["abstention"],
        "confiance": result["confiance"],
        "articles_sources": [s["numero_article"] for s in result["sources"]],
        "articles_cites_reponse": extract_cited_articles(result["reponse"]),
        # Laissé à None : à compléter par le spécialiste juridique après
        # relecture (1 = réponse correcte et bien formulée, 0 = incorrecte).
        "score_manuel": None,
    }


def load_already_done_ids(resume: bool) -> set[str]:
    if not resume or not RESULTS_PATH.exists():
        return set()
    done = {r["id"] for r in load_test_set(RESULTS_PATH)}
    if done:
        print(f"Reprise : {len(done)} question(s) déjà évaluée(s), non refaites.\n")
    return done


def format_duree(secondes: float) -> str:
    minutes, s = divmod(int(secondes), 60)
    return f"{minutes}m{s:02d}s" if minutes else f"{s}s"


def run_evaluation(test_set_path: Path | None = None, limit: int | None = None, resume: bool = False) -> None:
    questions = load_test_set(test_set_path)
    if limit:
        questions = questions[:limit]

    deja_faites = load_already_done_ids(resume)
    a_faire = [q for q in questions if q["id"] not in deja_faites]

    print(f"Évaluation de {len(a_faire)} question(s) sur {len(questions)} au total.")
    if a_faire:
        print("Chaque question appelle le LLM local : compte plusieurs secondes à ~1 minute par question.\n")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    mode_ecriture = "a" if (resume and RESULTS_PATH.exists()) else "w"
    if mode_ecriture == "w" and not resume:
        RESULTS_PATH.write_text("", encoding="utf-8")  # repart de zéro proprement

    durees = []
    with open(RESULTS_PATH, mode_ecriture, encoding="utf-8") as f:
        for i, question in enumerate(a_faire, start=1):
            debut = time.time()
            print(f"[{i}/{len(a_faire)}] {question['id']} : {question['question'][:55]}...", end=" ", flush=True)

            resultat = evaluate_question(question)
            duree = time.time() - debut
            durees.append(duree)

            f.write(json.dumps(resultat, ensure_ascii=False) + "\n")
            f.flush()  # écrit immédiatement sur disque : rien n'est perdu si le script est interrompu juste après

            moyenne = sum(durees) / len(durees)
            restant = moyenne * (len(a_faire) - i)
            statut = "ABSTENTION" if resultat["abstention_systeme"] else "réponse"
            print(f"[{format_duree(duree)}] ({statut}) — reste ~{format_duree(restant)}")

    print(f"\nRésultats -> {RESULTS_PATH}")

    tous_les_resultats = load_test_set(RESULTS_PATH)
    metrics = compute_metrics(tous_les_resultats)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Métriques -> {METRICS_PATH}\n")

    print_metrics_report(metrics)

    echecs = [
        r
        for r in tous_les_resultats
        if (r["type"] == "abstention" and not r["abstention_systeme"])
        or (r["type"] in ("reponse", "article_abroge") and r["abstention_systeme"])
    ]
    if echecs:
        print(f"\n⚠ {len(echecs)} question(s) avec un comportement d'abstention inattendu :")
        for r in echecs:
            print(f"  - {r['id']} ({r['type']}) : \"{r['question']}\" -> abstention_systeme={r['abstention_systeme']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="N'évaluer que les N premières questions (test rapide)")
    parser.add_argument("--resume", action="store_true", help="Reprendre une évaluation interrompue, sans refaire les questions déjà faites")
    args = parser.parse_args()
    run_evaluation(limit=args.limit, resume=args.resume)