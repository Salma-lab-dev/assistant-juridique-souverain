"""
BF5 - Calcul des métriques de performance à partir des résultats bruts
produits par run_evaluation.py.

Deux familles de métriques :

1. Métriques automatiques (calculables sans intervention humaine) :
   fondées sur la comparaison entre le comportement attendu (abstention
   ou non, articles attendus) et le comportement observé du système. Ces
   métriques mesurent la qualité de la RÉCUPÉRATION et de l'ABSTENTION,
   pas la qualité rédactionnelle de la réponse générée.

2. Le taux de bonnes réponses au sens strict (la réponse générée est-elle
   juridiquement correcte et bien formulée ?) ne peut pas être mesuré de
   façon fiable par un script : il nécessite la relecture d'un
   spécialiste juridique (voir BNF7 et le rôle "Spécialiste juridique"
   du diagramme de cas d'utilisation), via le champ "score_manuel" que
   ce script laisse à compléter.
"""
import re
from statistics import mean

ARTICLE_CITE_RE = re.compile(r"(?i)article\s+(\d+)")


def extract_cited_articles(texte_reponse: str) -> list[str]:
    """Extrait les numéros d'article explicitement cités dans une
    réponse générée (format attendu : "(Article N)"), pour mesurer la
    qualité des citations (BF5)."""
    return list(dict.fromkeys(ARTICLE_CITE_RE.findall(texte_reponse)))


def compute_metrics(results: list[dict]) -> dict:
    reponse_or_abroge = [r for r in results if r["type"] in ("reponse", "article_abroge")]
    abstention_attendue = [r for r in results if r["type"] == "abstention"]

    metrics = {"n_questions": len(results)}

    # --- Abstention ---
    if abstention_attendue:
        n_abstention_correcte = sum(1 for r in abstention_attendue if r["abstention_systeme"])
        metrics["taux_abstention_correcte"] = round(n_abstention_correcte / len(abstention_attendue), 3)
    else:
        metrics["taux_abstention_correcte"] = None

    if reponse_or_abroge:
        n_faux_positifs = sum(1 for r in reponse_or_abroge if r["abstention_systeme"])
        metrics["taux_faux_positifs_abstention"] = round(n_faux_positifs / len(reponse_or_abroge), 3)
    else:
        metrics["taux_faux_positifs_abstention"] = None

    # --- Qualité de la récupération (BF3) ---
    # Sur les questions où une réponse était attendue, l'article attendu
    # figure-t-il parmi les sources effectivement récupérées ?
    testables_rappel = [r for r in reponse_or_abroge if r["articles_attendus"] and not r["abstention_systeme"]]
    if testables_rappel:
        n_rappel_ok = sum(
            1
            for r in testables_rappel
            if set(r["articles_attendus"]) & set(r["articles_sources"])
        )
        metrics["rappel_sources"] = round(n_rappel_ok / len(testables_rappel), 3)
    else:
        metrics["rappel_sources"] = None

    # --- Qualité des citations dans la réponse générée (BF5) ---
    testables_citation = [r for r in reponse_or_abroge if r["articles_attendus"] and not r["abstention_systeme"]]
    if testables_citation:
        n_citation_ok = sum(
            1
            for r in testables_citation
            if set(r["articles_attendus"]) & set(r["articles_cites_reponse"])
        )
        metrics["precision_citations"] = round(n_citation_ok / len(testables_citation), 3)
    else:
        metrics["precision_citations"] = None

    # --- Taux de bonnes réponses (nécessite le score manuel du
    # spécialiste juridique — voir docstring du module) ---
    scores_manuels = [r["score_manuel"] for r in results if r.get("score_manuel") is not None]
    if scores_manuels:
        metrics["taux_bonnes_reponses_manuel"] = round(mean(scores_manuels), 3)
        metrics["n_questions_evaluees_manuellement"] = len(scores_manuels)
    else:
        metrics["taux_bonnes_reponses_manuel"] = None
        metrics["n_questions_evaluees_manuellement"] = 0

    return metrics


def print_metrics_report(metrics: dict) -> None:
    print("=" * 60)
    print("RAPPORT D'ÉVALUATION")
    print("=" * 60)
    print(f"Questions évaluées                    : {metrics['n_questions']}")
    print(f"Taux d'abstention correcte             : {_fmt(metrics['taux_abstention_correcte'])}")
    print(f"Taux de faux positifs d'abstention     : {_fmt(metrics['taux_faux_positifs_abstention'])}")
    print(f"Rappel des sources attendues           : {_fmt(metrics['rappel_sources'])}")
    print(f"Précision des citations                : {_fmt(metrics['precision_citations'])}")
    if metrics["n_questions_evaluees_manuellement"] > 0:
        print(
            f"Taux de bonnes réponses (validation manuelle, "
            f"n={metrics['n_questions_evaluees_manuellement']}) : {_fmt(metrics['taux_bonnes_reponses_manuel'])}"
        )
    else:
        print(
            "Taux de bonnes réponses (validation manuelle) : "
            "non renseigné — à compléter par le spécialiste juridique "
            "(champ 'score_manuel' dans resultats_evaluation.jsonl)"
        )
    print("=" * 60)


def _fmt(value) -> str:
    return "N/A" if value is None else f"{value:.1%}"