"""
BF5 (fin de Phase 3) - Calibration empirique du seuil de confiance.

Le score de confiance de chaque question (recherche sémantique dense)
est indépendant du seuil utilisé au moment de l'évaluation : il est
donc possible de RE-SIMULER, après coup, quelle aurait été la décision
d'abstention pour n'importe quelle valeur de seuil, sans avoir à
relancer toute l'évaluation (coûteuse en appels LLM) pour chaque valeur
testée.

Ce script balaie une plage de seuils et affiche, pour chacun :
- le taux d'abstention correcte (questions hors périmètre où le système
  s'abstient bien) ;
- le taux de faux positifs d'abstention (questions répondables où le
  système s'abstiendrait à tort).

Il n'y a pas de "meilleur" seuil dans l'absolu : c'est un arbitrage
entre deux risques (BNF1 - fiabilité). Ce script fournit les chiffres
pour trancher en connaissance de cause, il ne choisit pas à la place de
l'administrateur du système.

Usage :
    python src/evaluation/calibrate_threshold.py
"""
import json
from pathlib import Path

RESULTS_PATH = Path("data/eval/resultats_evaluation.jsonl")


def load_results() -> list[dict]:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"{RESULTS_PATH} introuvable. Lance d'abord "
            "python src/evaluation/run_evaluation.py pour produire des résultats réels."
        )
    results = []
    with open(RESULTS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def simulate_threshold(results: list[dict], threshold: float) -> dict:
    """Rejoue la décision d'abstention pour un seuil donné, à partir du
    score de confiance déjà enregistré (indépendant du seuil utilisé
    lors de l'évaluation initiale)."""
    abstention_attendue = [r for r in results if r["type"] == "abstention"]
    reponse_ou_abroge = [r for r in results if r["type"] in ("reponse", "article_abroge")]

    def abstient(r: dict) -> bool:
        return r["confiance"] < threshold

    n_abstention_ok = sum(1 for r in abstention_attendue if abstient(r))
    n_faux_positifs = sum(1 for r in reponse_ou_abroge if abstient(r))

    return {
        "seuil": threshold,
        "taux_abstention_correcte": round(n_abstention_ok / len(abstention_attendue), 3)
        if abstention_attendue
        else None,
        "taux_faux_positifs_abstention": round(n_faux_positifs / len(reponse_ou_abroge), 3)
        if reponse_ou_abroge
        else None,
        "n_faux_positifs_abstention": n_faux_positifs,
        "n_abstention_manquee": len(abstention_attendue) - n_abstention_ok,
    }


def sweep(results: list[dict], pas: float = 0.05) -> list[dict]:
    seuils = [round(i * pas, 2) for i in range(0, int(1 / pas) + 1)]
    return [simulate_threshold(results, s) for s in seuils]


def print_sweep_table(rows: list[dict]) -> None:
    print(f"{'Seuil':>6} | {'Abstention correcte':>20} | {'Faux positifs abstention':>25} | {'Erreurs totales':>15}")
    print("-" * 78)
    for row in rows:
        erreurs = row["n_faux_positifs_abstention"] + row["n_abstention_manquee"]
        ac = "N/A" if row["taux_abstention_correcte"] is None else f"{row['taux_abstention_correcte']:.0%}"
        fp = "N/A" if row["taux_faux_positifs_abstention"] is None else f"{row['taux_faux_positifs_abstention']:.0%}"
        marqueur = "  <-- minimum d'erreurs" if erreurs == min(r["n_faux_positifs_abstention"] + r["n_abstention_manquee"] for r in rows) else ""
        print(f"{row['seuil']:>6} | {ac:>20} | {fp:>25} | {erreurs:>15}{marqueur}")


def main():
    results = load_results()
    rows = sweep(results)

    print(f"Calibration sur {len(results)} questions évaluées.\n")
    print_sweep_table(rows)

    print(
        "\nRepère de lecture :\n"
        "- Un seuil BAS répond plus souvent, au risque de répondre sur des questions hors périmètre.\n"
        "- Un seuil HAUT s'abstient plus souvent, au risque de s'abstenir sur des questions "
        "pourtant répondables.\n"
        "- La colonne 'Erreurs totales' minimise la somme des deux erreurs, mais si tu préfères "
        "explicitement éviter les fausses réponses plutôt que les abstentions inutiles (cohérent "
        "avec BNF1 - fiabilité), privilégie un seuil légèrement AU-DESSUS du minimum indiqué.\n"
        "\nUne fois ton choix fait, mets à jour 'confidence_threshold' dans config/config.yaml."
    )


if __name__ == "__main__":
    main()