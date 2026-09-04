# Exécute l'intégralité du pipeline d'ingestion et d'indexation en une
# seule commande. Équivalent Windows de run_pipeline.sh.
#
# Usage :
#   .\scripts\run_pipeline.ps1

$ErrorActionPreference = "Stop"  # arrête le script immédiatement en cas d'erreur

Write-Host "=== 1/4 : Import du PDF brut ===" -ForegroundColor Cyan
python src\ingestion\import_documents.py

Write-Host ""
Write-Host "=== 2/4 : Nettoyage du texte ===" -ForegroundColor Cyan
python src\ingestion\cleaning.py

Write-Host ""
Write-Host "=== 3/4 : Découpage par article ===" -ForegroundColor Cyan
python src\ingestion\chunking.py

Write-Host ""
Write-Host "=== 4/4 : Indexation (bge-m3 + Chroma) ===" -ForegroundColor Cyan
Write-Host "Attention : cette étape télécharge bge-m3 (~2,3 Go) au premier lancement." -ForegroundColor Yellow
python src\indexing\chroma_client.py

Write-Host ""
Write-Host "=== Pipeline terminé ===" -ForegroundColor Green
Write-Host "Corpus indexé -> data\processed\chroma_db\"
Write-Host "Pour tester : python src\rag_core\pipeline.py"
Write-Host "Pour l'interface : streamlit run src\interface\app.py"