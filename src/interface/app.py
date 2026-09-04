"""
BF6 - Interface utilisateur web, développée avec Streamlit.

Cette interface n'appelle QUE pipeline.answer_question() : toute la
logique (recherche hybride, abstention, génération) reste dans
src/rag_core/, l'interface se contente de l'afficher. Ça garantit un
comportement identique entre l'interface, une utilisation en ligne de
commande et le futur moteur d'évaluation (BF5).

Aucune donnée n'est transmise à un service externe : la question posée
par le citoyen reste sur la machine qui exécute Streamlit (BNF2).
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rag_core"))
from pipeline import answer_question  # noqa: E402

from components import display_confidence_badge, display_source  # noqa: E402

st.set_page_config(
    page_title="Assistant Juridique — Code du travail",
    page_icon="⚖️",
    layout="centered",
)

st.title("⚖️ Assistant juridique souverain")
st.caption(
    "Recherche augmentée sur le Code du travail marocain (loi n° 65-99). "
    "Fonctionne entièrement en local — aucune question n'est transmise à un "
    "service externe."
)

st.info(
    "Ce système fournit une information juridique à titre indicatif, fondée "
    "sur le texte officiel du Code du travail. Il ne se substitue en aucun "
    "cas à un conseil juridique professionnel.",
    icon="ℹ️",
)

if "history" not in st.session_state:
    st.session_state.history = []

# Ré-affichage de l'historique de la session
for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander(f"📚 Sources consultées ({len(message['sources'])})"):
                for source in message["sources"]:
                    display_source(source)

query = st.chat_input("Posez votre question sur le Code du travail…")

if query:
    st.session_state.history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        result = None
        with st.spinner("Recherche dans le Code du travail et rédaction de la réponse…"):
            try:
                result = answer_question(query)
            except Exception as e:
                # On ne laisse jamais une erreur technique planter toute
                # l'interface (Ollama indisponible, mise à jour en cours,
                # coupure réseau lors du premier chargement du modèle,
                # RAM insuffisante...) : l'utilisateur voit un message
                # clair, et le détail technique reste disponible pour le
                # diagnostic sans polluer la conversation.
                erreur_type = type(e).__name__
                message_utilisateur = (
                    "Une erreur technique empêche de traiter cette question pour le moment. "
                    "Cela peut venir d'Ollama (non démarré, en cours de mise à jour, ou surchargé) "
                    "ou d'un problème de mémoire disponible. Vérifie qu'Ollama tourne "
                    "(`ollama ps` dans un terminal), ferme les applications inutiles, puis "
                    "réessaie cette même question."
                )
                st.error(message_utilisateur, icon="⚠️")
                with st.expander("Détail technique (pour diagnostic)"):
                    st.code(f"{erreur_type}: {e}")

        if result is not None:
            st.markdown(result["reponse"])
            display_confidence_badge(result["confiance"], result["abstention"])

            # BF7 : si la question a été détectée en arabe/darija et
            # traduite pour la recherche, on affiche la traduction de la
            # réponse en repli, clairement identifiée comme une aide à
            # la lecture et non comme une seconde réponse indépendante.
            if result.get("reponse_traduite"):
                with st.expander("🌐 Traduction en arabe (aide à la lecture)"):
                    st.caption(f"Question comprise en français : {result['question_traduite']}")
                    st.markdown(result["reponse_traduite"])

            if result["sources"]:
                with st.expander(f"📚 Sources consultées ({len(result['sources'])})"):
                    for source in result["sources"]:
                        display_source(source)

            st.session_state.history.append(
                {
                    "role": "assistant",
                    "content": result["reponse"],
                    "sources": result["sources"],
                }
            )
        else:
            # La question reste dans l'historique (déjà ajoutée ci-dessus),
            # mais on ne fabrique pas de fausse réponse d'assistant : la
            # prochaine question posée pourra retenter normalement.
            st.session_state.history.append(
                {
                    "role": "assistant",
                    "content": "⚠️ *Erreur technique lors du traitement de cette question, voir message ci-dessus.*",
                    "sources": [],
                }
            )

if st.session_state.history and st.sidebar.button("🗑️ Effacer la conversation"):
    st.session_state.history = []
    st.rerun()