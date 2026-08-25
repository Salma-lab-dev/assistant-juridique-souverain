"""
Tests unitaires pour src/rag_core/retriever.py.

Les fonctions dépendant de bge-m3 (recherche sémantique/lexicale réelle)
ne sont pas testées ici : elles nécessitent le modèle chargé, donc un
test d'intégration manuel (voir retriever.py exécuté directement) plutôt
qu'un test unitaire rapide. On teste ici tout ce qui est indépendant du
modèle : la fusion RRF, la détection de référence d'article, et le
lookup direct (qui ne lit que corpus.jsonl, sans embedding).
"""
import retriever


def test_rrf_favorise_le_document_premier_dans_les_deux_classements():
    semantique = ["a", "b", "c"]
    lexical = ["a", "c", "b"]

    scores = retriever.reciprocal_rank_fusion([semantique, lexical])

    assert scores["a"] > scores["b"]
    assert scores["a"] > scores["c"]


def test_rrf_document_absent_d_un_classement_penalise():
    semantique = ["a", "b"]
    lexical = ["a"]  # "b" absent du classement lexical

    scores = retriever.reciprocal_rank_fusion([semantique, lexical])

    assert scores["a"] > scores["b"]


def test_rrf_liste_vide_ne_plante_pas():
    scores = retriever.reciprocal_rank_fusion([[], []])
    assert scores == {}


def test_detection_reference_article_simple():
    numeros = retriever.detect_article_references("Que dit l'article 9 sur la discrimination ?")
    assert numeros == ["9"]


def test_detection_reference_article_insensible_a_la_casse():
    numeros = retriever.detect_article_references("ARTICLE 256 est-il toujours en vigueur ?")
    assert numeros == ["256"]


def test_detection_sans_reference_retourne_liste_vide():
    numeros = retriever.detect_article_references("Quelle est la durée du congé annuel ?")
    assert numeros == []


def test_detection_references_multiples_sans_doublon():
    numeros = retriever.detect_article_references("Compare l'article 9 et l'article 14, puis revois l'article 9.")
    assert numeros == ["9", "14"]


def test_lookup_direct_retrouve_article_existant(corpus_temporaire, config_temporaire, monkeypatch):
    retriever._full_corpus_by_article = None  # reset du singleton entre les tests
    resultats = retriever.direct_article_lookup("que dit l'article 14 ?", config_temporaire)

    assert len(resultats) == 1
    assert resultats[0]["numero_article"] == "14"
    assert resultats[0]["match_direct"] is True
    assert resultats[0]["score_rrf"] == 1.0


def test_lookup_direct_signale_article_abroge(config_temporaire):
    retriever._full_corpus_by_article = None
    resultats = retriever.direct_article_lookup("que dit l'article 256 ?", config_temporaire)

    assert len(resultats) == 1
    assert resultats[0]["abroge"] is True


def test_lookup_direct_numero_inexistant_retourne_vide(config_temporaire):
    retriever._full_corpus_by_article = None
    resultats = retriever.direct_article_lookup("que dit l'article 9999 ?", config_temporaire)

    assert resultats == []


def test_lookup_direct_sans_reference_retourne_vide(config_temporaire):
    retriever._full_corpus_by_article = None
    resultats = retriever.direct_article_lookup("quelle est la durée du congé annuel ?", config_temporaire)

    assert resultats == []