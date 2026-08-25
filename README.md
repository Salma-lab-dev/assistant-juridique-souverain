# Assistant Juridique Souverain — RAG sur le Code du travail marocain

Assistant de recherche juridique augmentée (RAG) répondant en langage
naturel à des questions sur le Code du travail marocain (loi n° 65-99),
en s'appuyant exclusivement sur le texte officiel et en citant
systématiquement ses sources. Le système fonctionne entièrement en
local : aucune donnée (question posée, passage du corpus) n'est jamais
transmise à un service externe, conformément à l'exigence de
souveraineté numérique du projet.

> **État : projet complet.** Les trois phases (corpus/indexation,
> génération/interface, évaluation) sont terminées et testées.

## Sommaire

- [Résultats](#résultats)
- [Fonctionnalités](#fonctionnalités)
- [Architecture](#architecture)
- [Stack technique](#stack-technique)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Structure du projet](#structure-du-projet)
- [Configuration](#configuration)
- [Dépannage](#dépannage)
- [Limites connues](#limites-connues)
- [Perspectives](#perspectives)

## Résultats

Évaluation sur un jeu de 50 questions de référence :

| Métrique | Résultat |
|---|---|
| Rappel des sources attendues | 93,5 % |
| Précision des citations | 87,0 % |
| Taux d'abstention correcte | 100 % |
| Faux positifs d'abstention | 0 % |
| Taux de bonnes réponses (triage qualitatif, 46 questions) | 71,7 % |

Seuil de confiance calibré empiriquement à **0,55** (contre 0,45 au
départ) à partir de ces résultats. Détails complets dans le rapport de
stage.

## Fonctionnalités

- ✅ **Ingestion** du Code du travail depuis le PDF officiel (206 pages),
  nettoyage automatique et découpage en 588 articles avec métadonnées
  complètes (livre, titre, chapitre, section, page source, référence
  légale).
- ✅ **Détection automatique des articles abrogés** (ex. article 256),
  exclus de la recherche mais conservés pour la traçabilité.
- ✅ **Indexation sémantique** des articles avec le modèle multilingue
  `bge-m3`, dans une base vectorielle **Chroma** persistée localement.
- ✅ **Recherche hybride** combinant recherche par sens (dense) et
  recherche par mots-clés (sparse), toutes deux produites nativement par
  `bge-m3`, fusionnées par *Reciprocal Rank Fusion* (RRF).
- ✅ **Récupération directe** d'un article explicitement cité par son
  numéro dans la question (ex. *« que dit l'article 9 »*).
- ✅ **Génération de réponse sourcée** par LLM local (Mistral 7B via
  Ollama), strictement ancrée dans les passages récupérés.
- ✅ **Abstention** automatique par seuil de confiance calibré, plutôt
  que de répondre à tort.
- ✅ **Interface web** Streamlit avec badge de confiance et panneau de
  sources transparent (scores sémantique, lexical, fusionné).
- ✅ **Gestion des salutations** : une simple politesse (« Bonjour »)
  reçoit une réponse d'accueil instantanée, sans recherche inutile.
- ✅ **Gestion d'erreurs robuste** : une panne d'Ollama ou un problème
  de ressources affiche un message clair plutôt que de faire planter
  l'interface.
- ✅ **Protocole d'évaluation** automatisé, calibration du seuil, et
  outillage pour la validation qualitative.
- ⏸️ **Reranking par cross-encodeur** : implémenté (`src/rag_core/reranker.py`)
  mais désactivé par défaut, voir [Limites connues](#limites-connues).
- ⏳ Extension multilingue (darija/arabe) : non réalisée, objectif secondaire.

## Architecture

```
PDF brut (Code du travail)
        │
        ▼
┌───────────────────┐
│  Couche Ingestion  │  import → nettoyage → découpage par article
└───────────────────┘
        │
        ▼
   corpus.jsonl (588 articles structurés)
        │
        ▼
┌───────────────────────────────────────────┐
│  Couche Indexation (locale, souveraine)    │
│  bge-m3 → vecteurs denses (Chroma)         │
│         → poids lexicaux sparse (JSONL)    │
└───────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────┐
│  Cœur RAG                                  │
│  recherche hybride (dense+sparse, RRF)     │
│  + récupération directe par n° d'article   │
│  → seuil de confiance → abstention ou LLM  │
│  → génération ancrée + citation + garde-fou│
└───────────────────────────────────────────┘
        │
        ▼
   Interface Streamlit (sources, scores, confiance)
```

## Stack technique

| Composant | Outil | Justification |
|---|---|---|
| Extraction PDF | `pdfplumber` | Préserve la mise en page ligne par ligne |
| Modèle d'embedding | `bge-m3` (BAAI) | Dense + sparse natifs, multilingue |
| Bibliothèque d'inférence | `FlagEmbedding` | Seule à exposer les sorties dense et sparse natives |
| Base vectorielle | `Chroma` | Embarquée, locale, suffisante pour 588 documents |
| Fusion de classements | RRF (implémentation maison) | Combine deux échelles de score non comparables |
| LLM de génération | Mistral 7B Instruct (quantifié GGUF) | Local via Ollama, sans API externe |
| Interface | `Streamlit` | Rapide à mettre en œuvre, bon niveau d'abstraction |
| Config | `PyYAML` | Centralise tous les paramètres |
| Tests | `pytest` | 23 tests, découpage/RRF/abstention |

Aucun framework d'orchestration RAG (LangChain, LlamaIndex) n'est
utilisé, choix assumé pour garder un contrôle fin sur chaque étape,
nécessaire à l'évaluation rigoureuse du système.

## Installation

```powershell
python -m venv venv
venv\Scripts\activate          # Linux/Mac : source venv/bin/activate
pip install -r requirements.txt
```

Place le PDF source dans `data/raw/code_du_travail.pdf`. Installe
[Ollama](https://ollama.com) séparément, puis :

```powershell
ollama pull mistral:7b-instruct-q4_0
```

## Utilisation

Toutes les commandes s'exécutent **depuis la racine du projet**.

### 1. Pipeline d'ingestion

```powershell
python src\ingestion\import_documents.py
python src\ingestion\cleaning.py
python src\ingestion\chunking.py
```

### 2. Indexation

```powershell
python src\indexing\chroma_client.py
```

> Le premier lancement télécharge bge-m3 (~2,3 Go). Les lancements
> suivants utilisent le cache local.

### 3. Interface web

```powershell
streamlit run src\interface\app.py
```

### 4. Évaluation

```powershell
python src\evaluation\run_evaluation.py --limit 3   # test rapide
python src\evaluation\run_evaluation.py               # jeu complet (long)
python src\evaluation\calibrate_threshold.py           # calibration du seuil
python src\evaluation\validate_manually.py             # notation qualitative
```

## Structure du projet

```
Assistant juridique/
├── data/
│   ├── raw/                       # PDF source
│   ├── processed/                 # corpus.jsonl, chroma_db/, sparse_weights.jsonl
│   └── eval/                      # questions de référence, résultats, métriques
├── src/
│   ├── ingestion/                 # import, nettoyage, découpage
│   ├── indexing/                  # embedding (bge-m3), Chroma
│   ├── rag_core/                  # retriever, confidence, generator, reranker, pipeline
│   ├── interface/                 # app.py, components.py (Streamlit)
│   └── evaluation/                # jeu de questions, métriques, calibration
├── config/
│   └── config.yaml
├── tests/
├── requirements.txt
└── README.md
```

## Configuration

Tous les paramètres sont centralisés dans `config/config.yaml`, y
compris le seuil de confiance calibré et l'activation optionnelle du
reranking.

## Dépannage

Problèmes réellement rencontrés pendant le développement, avec leur
solution :

| Symptôme | Cause | Solution |
|---|---|---|
| Import très lent au démarrage (Windows) | Antivirus scannant les fichiers de `transformers` | Exclure le dossier `venv` de Windows Defender |
| Blocage prolongé sans message | Ollama en cours de mise à jour automatique | `ollama ps` pour vérifier ; fermer/relancer Ollama si besoin |
| Ollama montre `Stopping...` | RAM insuffisante (bge-m3 + LLM + apps ouvertes) | Fermer Chrome/VS Code avant de lancer une évaluation longue |
| Erreur `JSONDecodeError` sur `questions_reference.jsonl` | Deux entrées collées sur une ligne | `test_set_loader.py` est déjà robuste à ce cas ; sinon vérifier le fichier |

## Limites connues

- Le découpage par article repose sur des expressions régulières
  calibrées pour ce document précis ; non garanti sur un autre texte de
  loi sans adaptation.
- Le seuil de confiance calibré (0,55) correspond à un optimum étroit
  sur le jeu de 50 questions, pas à un large plateau de sécurité.
- Le triage qualitatif des réponses (71,7 %) a été réalisé rapidement,
  sans expertise juridique validée ; deux cas d'hallucination malgré un
  bon ancrage ont été identifiés et documentés dans le rapport.
- Le reranking par cross-encodeur (`bge-reranker-v2-m3`) est implémenté
  mais désactivé par défaut : une incompatibilité entre les versions de
  `FlagEmbedding` et `transformers` installées provoque une erreur
  (`AttributeError: XLMRobertaTokenizer has no attribute
  prepare_for_model`), non résolue après tentative de mise à jour des
  dépendances.
- Le système ne fournit pas de conseil juridique personnalisé ; chaque
  réponse rappelle son caractère strictement informatif.

## Perspectives

- Renforcement du prompt de génération pour réduire les hallucinations
  résiduelles malgré un bon ancrage.
- Résolution de l'incompatibilité logicielle bloquant le reranking.
- Extension multilingue (darija, arabe).
- Élargissement à d'autres corpus juridiques marocains.
- Validation par un spécialiste juridique, en remplacement du triage
  qualitatif rapide réalisé faute de temps.