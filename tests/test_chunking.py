"""
Tests unitaires pour src/ingestion/chunking.py.

Utilise des pages synthétiques minimales plutôt que le vrai PDF, pour
des tests rapides, déterministes et indépendants du fichier source.
"""
from chunking import chunk_pages


def test_decoupe_deux_articles_simples():
    pages = [
        {
            "page_number": 1,
            "text": (
                "Livre premier : Des conventions relatives au travail\n"
                "Titre premier : Du contrat de travail\n"
                "Article 13\n"
                "La période d'essai est définie ici.\n"
                "Article 14\n"
                "La durée est de trois mois pour les cadres.\n"
            ),
        }
    ]
    chunks, anomalies = chunk_pages(pages)

    assert len(chunks) == 2
    assert chunks[0]["numero_article"] == "13"
    assert chunks[1]["numero_article"] == "14"
    assert "trois mois" in chunks[1]["texte"]
    assert anomalies == []


def test_metadonnees_hierarchiques_heritees():
    """Un article doit hériter du dernier Livre/Titre/Chapitre/Section
    rencontré avant lui, même sur une page antérieure."""
    pages = [
        {
            "page_number": 1,
            "text": (
                "Livre préliminaire\n"
                "Titre III : Dispositions générales\n"
                "Article 9\n"
                "Est interdite toute discrimination.\n"
            ),
        }
    ]
    chunks, _ = chunk_pages(pages)

    assert chunks[0]["livre"] == "Livre préliminaire"
    assert chunks[0]["titre"] == "Titre III : Dispositions générales"
    assert chunks[0]["chapitre"] is None


def test_article_quasi_vide_marque_comme_abroge():
    """Un article sans contenu substantiel (moins de 20 caractères)
    doit être détecté et marqué comme probablement abrogé (cas réel
    rencontré : article 256 du Code du travail)."""
    pages = [
        {
            "page_number": 1,
            "text": "Article 255\nContenu normal de l'article.\nArticle 256\nArticle 257\nContenu de l'article suivant.\n",
        }
    ]
    chunks, _ = chunk_pages(pages)
    chunk_256 = next(c for c in chunks if c["numero_article"] == "256")

    assert chunk_256["abroge"] is True
    assert "abrogé" in chunk_256["texte"].lower()


def test_correction_numero_article_avec_note_collee():
    """Un numéro de note en exposant collé au numéro d'article (ex:
    '25635' au lieu de '256' + note 35) doit être détecté et corrigé
    par validation séquentielle."""
    pages = [
        {
            "page_number": 1,
            "text": "Article 255\nTexte 255.\nArticle 25635\nArticle 257\nTexte 257.\n",
        }
    ]
    chunks, anomalies = chunk_pages(pages)
    numeros = [c["numero_article"] for c in chunks]

    assert "256" in numeros
    assert "25635" not in numeros
    assert ("25635", "256") in anomalies


def test_titres_suivants_retires_en_fin_de_chunk():
    """Les lignes de titre du chapitre/section suivant, intercalées
    entre la fin d'un article et le marqueur du suivant, ne doivent pas
    polluer le texte de l'article courant."""
    pages = [
        {
            "page_number": 1,
            "text": (
                "Article 8\n"
                "Contenu de l'article 8.\n"
                "Titre III : Dispositions générales\n"
                "Article 9\n"
                "Contenu de l'article 9.\n"
            ),
        }
    ]
    chunks, _ = chunk_pages(pages)
    chunk_8 = next(c for c in chunks if c["numero_article"] == "8")

    assert "Titre III" not in chunk_8["texte"]
    assert chunk_8["texte"] == "Contenu de l'article 8."


def test_annexe_tronquee_apres_dernier_article():
    """Le contenu suivant un marqueur de fin de texte légal (table des
    matières) ne doit jamais être rattaché au dernier article."""
    pages = [
        {
            "page_number": 1,
            "text": (
                "Article 589\n"
                "Dernier article du code.\n"
                "TABLE DES MATIÈRES\n"
                "Chapitre 1 ......... 5\n"
                "Chapitre 2 ......... 12\n"
            ),
        }
    ]
    chunks, _ = chunk_pages(pages)
    chunk_589 = chunks[-1]

    assert "TABLE DES MATIÈRES" not in chunk_589["texte"]
    assert chunk_589["texte"] == "Dernier article du code."


def test_articles_a_cheval_sur_deux_pages():
    """Un article dont le contenu est réparti sur deux pages doit être
    recomposé intégralement (cas fréquent dans le vrai PDF)."""
    pages = [
        {"page_number": 1, "text": "Article 20\nDébut du contenu de l'article 20,"},
        {"page_number": 2, "text": "qui se termine sur la page suivante.\nArticle 21\nAutre article.\n"},
    ]
    chunks, _ = chunk_pages(pages)
    chunk_20 = next(c for c in chunks if c["numero_article"] == "20")

    assert "Début du contenu" in chunk_20["texte"]
    assert "qui se termine sur la page suivante" in chunk_20["texte"]
    assert chunk_20["page_source"] == 1