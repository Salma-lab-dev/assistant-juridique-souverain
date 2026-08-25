"""
BF5 - Validation manuelle des réponses générées, en complément des
métriques automatiques (voir docstring de metrics.py : le taux de
bonnes réponses au sens strict nécessite une relecture humaine, aucun
script ne peut juger seul de la justesse juridique d'une réponse).

Interface en ligne de commande : affiche question par question la
réponse générée face au résumé attendu, et enregistre immédiatement la
note donnée (1 = correcte et bien formulée, 0 = incorrecte) — rien
n'est perdu si tu interromps en cours de route (Ctrl+C), tu peux
reprendre plus tard, les questions déjà notées ne sont pas redemandées.

Usage :
    python src/evaluation/validate_manually.py
"""
import json
from pathlib import Path

RESULTS_PATH = Path("data/eval/resultats_evaluation.jsonl")


def load_results() -> list[dict]:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"{RESULTS_PATH} introuvable. Lance d'abord run_evaluation.py.")
    results = []
    with open(RESULTS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def save_results(results: list[dict]) -> None:
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def demander_score(prompt: str) -> int | None:
    """Demande une note à l'utilisateur, avec validation de la saisie.
    Retourne None si l'utilisateur choisit de passer la question."""
    while True:
        reponse = input(prompt).strip().lower()
        if reponse in ("1", "o", "oui"):
            return 1
        if reponse in ("0", "n", "non"):
            return 0
        if reponse in ("s", "skip", ""):
            return None
        print("  Réponds par 1 (correcte), 0 (incorrecte), ou s (passer / je ne sais pas).")


def main():
    results = load_results()

    # On ne note QUE les questions où une réponse a été générée : une
    # abstention n'a pas de "justesse juridique" à évaluer de la même
    # façon (elle est déjà mesurée par les métriques automatiques
    # d'abstention correcte/faux positif).
    a_noter = [
        r for r in results if r["type"] in ("reponse", "article_abroge") and r.get("score_manuel") is None
    ]

    deja_notees = sum(1 for r in results if r.get("score_manuel") is not None)
    print(f"{deja_notees} question(s) déjà notée(s), {len(a_noter)} restant(es) à noter.\n")

    if not a_noter:
        print("Rien à faire : toutes les réponses générées ont déjà une note.")
        return

    print("Pour chaque question : tape 1 (réponse correcte et bien formulée), 0 (incorrecte),")
    print("ou 's' pour passer sans noter (tu pourras y revenir plus tard). Ctrl+C pour arrêter à tout moment.\n")

    resultats_par_id = {r["id"]: r for r in results}

    try:
        for i, r in enumerate(a_noter, start=1):
            print("=" * 78)
            print(f"[{i}/{len(a_noter)}] {r['id']} ({r['difficulte']})")
            print(f"\nQuestion : {r['question']}")
            print(f"\nRéponse attendue (résumé) : {r['reponse_attendue_resume']}")
            print(f"\nRéponse générée par le système :\n{r['reponse_systeme']}")
            print(f"\nSources citées : {r['articles_cites_reponse']} | Sources récupérées : {r['articles_sources']}")

            score = demander_score("\n>> Note (1/0/s) : ")
            if score is not None:
                resultats_par_id[r["id"]]["score_manuel"] = score
                save_results(list(resultats_par_id.values()))  # sauvegarde immédiate
                print(f"  Enregistré : {score}\n")
            else:
                print("  Passé.\n")
    except KeyboardInterrupt:
        print("\n\nInterrompu — tout ce qui a été noté est déjà sauvegardé. Relance ce script pour continuer.")

    total_notees = sum(1 for r in resultats_par_id.values() if r.get("score_manuel") is not None)
    print(f"\n{total_notees} question(s) notée(s) au total sur {len(results)}.")


if __name__ == "__main__":
    main()