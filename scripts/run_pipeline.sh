#!/usr/bin/env bash
#
# Exécute l'intégralité du pipeline d'ingestion et d'indexation en une
# seule commande : nettoyage, découpage, indexation. Correspond à la
# relation d'inclusion identifiée dans le diagramme de cas d'utilisation
# entre ces trois opérations (voir chapitre Modélisation du rapport).
#
# Usage :
#   bash scripts/run_pipeline.sh
#
# Sous Windows, lancer via Git Bash (installé avec Git for Windows) :
#   les commandes PowerShell équivalentes sont indiquées en commentaire
#   à chaque étape si Git Bash n'est pas disponible.

set -e  # arrête le script immédiatement en cas d'erreur, plutôt que de continuer sur un état incohérent

echo "=== 1/4 : Import du PDF brut ==="
python src/ingestion/import_documents.py

echo ""
echo "=== 2/4 : Nettoyage du texte ==="
python src/ingestion/cleaning.py

echo ""
echo "=== 3/4 : Découpage par article ==="
python src/ingestion/chunking.py

echo ""
echo "=== 4/4 : Indexation (bge-m3 + Chroma) ==="
echo "Attention : cette étape télécharge bge-m3 (~2,3 Go) au premier lancement."
python src/indexing/chroma_client.py

echo ""
echo "=== Pipeline terminé ==="
echo "Corpus indexé -> data/processed/chroma_db/"
echo "Pour tester : python src/rag_core/pipeline.py"
echo "Pour l'interface : streamlit run src/interface/app.py"