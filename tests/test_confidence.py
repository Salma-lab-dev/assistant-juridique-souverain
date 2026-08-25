"""
Tests unitaires pour src/rag_core/confidence.py.

La recherche sémantique réelle (bge-m3) est simulée par monkeypatch,
pour tester uniquement la logique de décision d'abstention — rapide et
indépendant du modèle.
"""
import confidence


def test_pas_abstention_si_score_au_dessus_du_seuil(monkeypatch, config_temporaire):
    monkeypatch.setattr(
        confidence, "semantic_search", lambda query, config=None, top_k=1: [{"score": 0.68}]
    )
    abstention, score = confidence.should_abstain("Durée période essai cadre ?", [], config_temporaire)

    assert abstention is False
    assert score == 0.68


def test_abstention_si_score_sous_le_seuil(monkeypatch, config_temporaire):
    monkeypatch.setattr(
        confidence, "semantic_search", lambda query, config=None, top_k=1: [{"score": 0.10}]
    )
    abstention, score = confidence.should_abstain("Prix moyen d'une baguette ?", [], config_temporaire)

    assert abstention is True
    assert score == 0.10


def test_score_egal_au_seuil_ne_declenche_pas_abstention(monkeypatch, config_temporaire):
    """Le seuil est un minimum inclusif : "en dessous de ce score, le
    système doit s'abstenir" (cf. commentaire de config.yaml) signifie
    qu'un score strictement inférieur déclenche l'abstention, mais un
    score égal au seuil est jugé suffisant pour répondre."""
    seuil = config_temporaire["retrieval"]["confidence_threshold"]
    monkeypatch.setattr(
        confidence, "semantic_search", lambda query, config=None, top_k=1: [{"score": seuil}]
    )
    abstention, _ = confidence.should_abstain("Question limite", [], config_temporaire)

    assert abstention is False


def test_correspondance_directe_jamais_d_abstention(monkeypatch, config_temporaire):
    """Une correspondance directe par numéro d'article est certaine par
    construction : elle ne doit jamais déclencher l'abstention, même si
    (hypothétiquement) la recherche sémantique renverrait un score très
    faible pour cette même question."""
    monkeypatch.setattr(
        confidence, "semantic_search", lambda query, config=None, top_k=1: [{"score": 0.0}]
    )
    resultats_avec_match_direct = [{"match_direct": True, "numero_article": "9"}]

    abstention, score = confidence.should_abstain(
        "que dit l'article 9 ?", resultats_avec_match_direct, config_temporaire
    )

    assert abstention is False
    assert score == 1.0


def test_aucun_resultat_semantique_retourne_confiance_nulle(monkeypatch, config_temporaire):
    monkeypatch.setattr(confidence, "semantic_search", lambda query, config=None, top_k=1: [])
    abstention, score = confidence.should_abstain("question quelconque", [], config_temporaire)

    assert score == 0.0
    assert abstention is True