"""
BF6 - Éléments d'affichage réutilisables de l'interface web.

Isolé de app.py pour que la mise en forme (BNF5 - transparence : montrer
systématiquement les passages sources) puisse évoluer sans toucher à la
logique de navigation/état de la page principale.
"""
import streamlit as st


def display_source(source: dict) -> None:
    """Affiche un passage source avec ses métadonnées de traçabilité et
    ses scores de pertinence (BNF5 : l'utilisateur doit pouvoir vérifier
    lui-même l'information fournie)."""
    statut = " ⚠️ ARTICLE ABROGÉ" if source.get("abroge") else ""
    st.markdown(f"**Article {source['numero_article']}{statut}**")

    fil_ariane = " > ".join(
        p for p in [source.get("livre"), source.get("titre"), source.get("chapitre"), source.get("section")] if p
    )
    if fil_ariane:
        st.caption(fil_ariane)

    texte = source.get("texte", "")
    apercu = texte[:400] + ("…" if len(texte) > 400 else "")
    st.text(apercu)

    badges = []
    if source.get("match_direct"):
        badges.append("🎯 correspondance directe (numéro d'article cité)")
    if "score" in source:
        badges.append(f"score sémantique : {source['score']}")
    if "score_sparse" in source:
        badges.append(f"score lexical : {source['score_sparse']}")
    if "score_rrf" in source:
        badges.append(f"score fusionné (RRF) : {source['score_rrf']}")
    if badges:
        st.caption(" · ".join(badges))

    st.divider()


def display_confidence_badge(confiance: float, abstention: bool) -> None:
    """Indicateur visuel simple du niveau de confiance de la réponse."""
    if abstention:
        st.caption(f"🔴 Confiance insuffisante ({confiance:.2f}) — abstention")
    elif confiance >= 0.6:
        st.caption(f"🟢 Confiance élevée ({confiance:.2f})")
    else:
        st.caption(f"🟡 Confiance modérée ({confiance:.2f})")