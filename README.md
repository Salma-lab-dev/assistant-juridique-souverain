# Assistant Juridique Souverain — RAG sur le Code du travail marocain

Assistant de recherche juridique augmentée (RAG) répondant en langage
naturel à des questions sur le Code du travail marocain (loi n° 65-99),
en s'appuyant exclusivement sur le texte officiel et en citant
systématiquement ses sources. Le système fonctionne entièrement en
local : aucune donnée (question posée, passage du corpus) n'est jamais
transmise à un service externe, conformément à l'exigence de
souveraineté numérique du projet.

> **État : cœur du système terminé et évalué.** Les trois phases
> techniques (corpus/indexation, génération/interface, évaluation
> quantitative) sont terminées et testées. Une couche d'extension
> multilingue (BF7, ambition secondaire de l'offre de stage) est
> implémentée et fonctionnelle, mais désactivée par défaut tant qu'elle
> n'a pas été évaluée formellement. Restent en cours : la validation
> qualitative manuelle complète et la rédaction du rapport de stage,
> voir [Limites connues](#limites-connues) et [Perspectives](#perspectives).

## Sommaire

- [Résultats](#résultats)
- [Fonctionnalités](#fonctionnalités)
- [Architecture](#architecture)
- [Stack technique](#stack-technique)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Structure du projet](#structure-du-projet)
- [Configuration](#configuration)
- [Guide de développement](#guide-de-développement)
- [Dépannage](#dépannage)
- [Limites connues](#limites-connues)
- [Perspectives](#perspectives)

## Résultats

Évaluation sur un jeu de 50 questions de référence (droit du travail
uniquement, en français) :

| Métrique | Résultat |
|---|---|
| Rappel des sources attendues | 93,5 % |
| Précision des citations | 87,0 % |
| Taux d'abstention correcte | 100 % |
| Faux positifs d'abstention | 0 % |
| Taux de bonnes réponses (triage qualitatif, 46/50 questions relues) | 71,7 % |

Seuil de confiance calibré empiriquement à **0,55** (contre 0,45 au
départ), arbitrage assumé en faveur de la fiabilité : minimiser le
risque de fausse réponse plutôt que l'abstention inutile. Détails
complets dans le rapport de stage.

> Le triage qualitatif ci-dessus a été réalisé par relecture rapide,
> **sans validation par un spécialiste juridique** (voir
> [Limites connues](#limites-connues)) ; le champ `score_manuel` du
> protocole d'évaluation reste donc partiellement renseigné. Ce jeu de
> test ne couvre que des questions en français : la couche multilingue
> (BF7) n'est pas comprise dans ces chiffres.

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
- 🧪 **Extension multilingue — couche pivot (BF7)** : implémentée dans
  `src/rag_core/translator.py`, activable via `config.yaml`
  (`multilingual.enabled`). Détecte une question posée en arabe/darija
  transcrite en alphabet arabe, la traduit vers le français pour la
  recherche et la génération, puis retraduit la réponse en arabe pour
  affichage (jamais l'inverse : le texte de loi fait toujours autorité
  dans sa langue d'origine, le français). **Désactivée par défaut** tant
  qu'elle n'a pas été évaluée quantitativement, voir
  [Limites connues](#limites-connues).
- ⏸️ **Reranking par cross-encodeur** : implémenté (`src/rag_core/reranker.py`)
  mais désactivé par défaut, voir [Limites connues](#limites-connues).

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
│  Couche linguistique (BF7, optionnelle,    │
│  désactivée par défaut)                    │
│  détection langue → traduction → français  │
│  (traduit pour comprendre, jamais autorité)│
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
   Interface Streamlit (sources, scores, confiance,
   traduction en aide à la lecture si activée)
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
| Traduction (BF7) | LLM local via Ollama | Même infrastructure souveraine que la génération, aucun appel externe |
| Interface | `Streamlit` | Rapide à mettre en œuvre, bon niveau d'abstraction |
| Config | `PyYAML` | Centralise tous les paramètres |
| Secrets locaux | `python-dotenv` | Charge `.env` (token HF optionnel, host Ollama), jamais committé |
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

Optionnel : copie `.env.example` en `.env` pour renseigner un token
Hugging Face (`HF_TOKEN`, supprime un avertissement au démarrage) ou
surcharger l'adresse d'Ollama (`OLLAMA_HOST`).

## Utilisation

Toutes les commandes s'exécutent **depuis la racine du projet**.

### Pipeline complet en une commande

```powershell
.\scripts\run_pipeline.ps1        # Windows
bash scripts/run_pipeline.sh      # Linux/Mac ou Git Bash
```

Ou étape par étape :

### 1. Ingestion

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

Pour activer la couche multilingue (BF7) dans l'interface, passer
`multilingual.enabled: true` dans `config/config.yaml` (voir
[Configuration](#configuration)) — désactivée par défaut, à activer en
connaissance de cause (voir [Limites connues](#limites-connues)).

### 4. Évaluation

```powershell
python src\evaluation\run_evaluation.py --limit 3   # test rapide
python src\evaluation\run_evaluation.py               # jeu complet (long)
python src\evaluation\calibrate_threshold.py           # calibration du seuil
python src\evaluation\validate_manually.py             # notation qualitative
```

### 5. Tests

```powershell
pytest tests/ -v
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
│   ├── rag_core/                  # retriever, confidence, generator, translator (BF7),
│   │                               reranker, pipeline
│   ├── interface/                 # app.py, components.py (Streamlit)
│   └── evaluation/                # jeu de questions, métriques, calibration
├── config/
│   └── config.yaml
├── scripts/
│   ├── run_pipeline.sh
│   └── run_pipeline.ps1
├── tests/
├── .env.example
├── requirements.txt
└── README.md
```

## Configuration

Tous les paramètres sont centralisés dans `config/config.yaml`, y
compris le seuil de confiance calibré, l'activation optionnelle du
reranking, et l'activation optionnelle de la couche multilingue
(`multilingual.enabled`, **désactivée par défaut** tant qu'elle n'a pas
été formellement évaluée). Aucune valeur n'est codée en dur ailleurs
dans le code : toute modification de comportement passe par ce fichier.

## Guide de développement

Cette section s'adresse à quiconque reprend ce projet, que ce soit pour
le continuer, l'auditer, ou simplement le comprendre rapidement.

### Comprendre le flux d'une question

Le point d'entrée unique du système est `src/rag_core/pipeline.py`,
fonction `answer_question(query)`. **Tout nouveau code appelant le
système (interface, évaluation, script one-off) doit passer par cette
fonction**, jamais par les modules internes (`retriever`, `confidence`,
`generator`) directement : c'est elle qui garantit que la traduction,
l'abstention et l'ancrage sont systématiquement appliqués, quel que
soit l'appelant. Le flux interne, dans l'ordre :

1. `translator.py` : détection de langue et traduction éventuelle (si `multilingual.enabled`)
2. `embedding.py` : encodage de la question (dense + sparse, un seul appel au modèle)
3. `retriever.py` : recherche hybride (RRF) ou récupération directe par numéro d'article
4. `confidence.py` : décision d'abstention selon le seuil calibré
5. `generator.py` : génération de la réponse si non-abstention, disclaimer ajouté par code
6. `translator.py` à nouveau : traduction de la réponse si la question l'exigeait

### Conventions de code du projet

- **Configuration centralisée** : toute constante métier (seuils, noms de modèles, chemins) va dans `config.yaml`, jamais codée en dur dans un module.
- **Singletons pour les modèles lourds** : `embedding.py` et `reranker.py` chargent leur modèle une seule fois par processus (variable globale `_model`), pour éviter de recharger bge-m3/le reranker à chaque appel. Respecter ce pattern pour tout nouveau modèle ajouté.
- **Fonctionnalités optionnelles désactivables** : `reranking` et `multilingual` suivent le même pattern (`config["nom_fonctionnalité"]["enabled"]`, vérifié en tête de fonction, comportement strictement inchangé si `false`). Toute nouvelle extension doit suivre ce pattern plutôt que de modifier le chemin par défaut.
- **Tests sur données synthétiques** : les tests unitaires (`tests/`) n'utilisent jamais le vrai corpus ni un vrai modèle, uniquement des petites fixtures et des mocks (voir `tests/conftest.py`), pour rester rapides et indépendants de l'état du corpus.
- **Docstrings de module explicatives** : chaque fichier commence par un docstring expliquant *pourquoi* ce choix technique a été fait, pas seulement *ce que* fait le code — à maintenir pour toute nouvelle contribution.

### Ajouter un nouveau corpus juridique

L'architecture a été pensée pour ça (BNF6) :

1. Ajouter le PDF source dans `data/raw/`
2. Adapter (ou dupliquer) `src/ingestion/chunking.py` : les regex de découpage (`ARTICLE_RE`, `LIVRE_RE`, etc.) sont calibrées pour la mise en page du Code du travail — probablement à ajuster pour un autre texte
3. Ajouter un champ `code_source` distinct dans les métadonnées du chunk pour différencier les corpus
4. Ré-indexer (`chroma_client.py` gère déjà plusieurs documents dans une même collection tant que les métadonnées les distinguent)
5. Étendre `data/eval/questions_reference.jsonl` avec des questions couvrant le nouveau corpus, ou construire un jeu séparé

### Ajouter une nouvelle fonctionnalité au pipeline

Suivre le pattern déjà utilisé par `reranker.py` et `translator.py` :

1. Nouveau module dans `src/rag_core/`, avec section de config dédiée dans `config.yaml` (`enabled: false` par défaut si expérimental)
2. Import différé dans `pipeline.py` si le module charge un modèle lourd (voir comment `reranker` est importé seulement si `reranking.enabled`)
3. Test unitaire avec mock dans `tests/`
4. Mise à jour du README (section Fonctionnalités + Limites connues si applicable)

### Déboguer un problème d'indexation ou de recherche

```powershell
python src\rag_core\retriever.py     # teste hybrid_search() sur une question fixe
python src\rag_core\reranker.py      # teste le reranking isolément (si activé)
python src\indexing\chroma_client.py # ré-indexe et teste search() isolément
```

Chaque module a un bloc `if __name__ == "__main__":` exécutable
indépendamment, précisément pour permettre ce genre de diagnostic
ciblé sans repasser par toute la chaîne.

### Roadmap technique suggérée pour une suite du projet

Par ordre de valeur ajoutée probable, voir aussi
[Perspectives](#perspectives) pour le détail :

1. Terminer la validation manuelle (`validate_manually.py`) sur les questions restantes
2. Construire un jeu de questions arabe/darija et évaluer formellement BF7 avant de l'activer par défaut
3. Résoudre l'incompatibilité `FlagEmbedding`/`transformers` bloquant le reranking (probablement en isolant les versions dans un environnement dédié)
4. Travailler le prompt de génération sur les deux cas d'hallucination identifiés (voir rapport de stage)

## Dépannage

Problèmes réellement rencontrés pendant le développement, avec leur
solution :

| Symptôme | Cause | Solution |
|---|---|---|
| Import très lent au démarrage (Windows) | Antivirus scannant les fichiers de `transformers` | Exclure le dossier `venv` de Windows Defender |
| Blocage prolongé sans message | Ollama en cours de mise à jour automatique | `ollama ps` pour vérifier ; fermer/relancer Ollama si besoin |
| Ollama montre `Stopping...` | RAM insuffisante (bge-m3 + LLM + apps ouvertes) | Fermer Chrome/VS Code avant de lancer une évaluation longue |
| Erreur `JSONDecodeError` sur `questions_reference.jsonl` | Deux entrées collées sur une ligne | `test_set_loader.py` est déjà robuste à ce cas ; sinon vérifier le fichier |
| `AttributeError: XLMRobertaTokenizer has no attribute prepare_for_model` | Incompatibilité `FlagEmbedding`/`transformers` (reranking) | Non résolu ; laisser `reranking.enabled: false` |

## Limites connues

- Le découpage par article repose sur des expressions régulières
  calibrées pour ce document précis ; non garanti sur un autre texte de
  loi sans adaptation (voir [Guide de développement](#guide-de-développement)
  pour l'adapter).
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
- **La couche multilingue (BF7) est implémentée mais désactivée par
  défaut, faute d'évaluation quantitative** : le jeu de 50 questions de
  référence est entièrement en français, donc les métriques de la
  section [Résultats](#résultats) ne mesurent en rien la qualité de la
  détection de langue, de la traduction, ni de l'ancrage des réponses
  une fois la question traduite. Elle a été testée manuellement de
  façon ponctuelle, sans protocole systématique. Considérer cette
  fonctionnalité comme un prototype fonctionnel plutôt que comme un
  résultat validé ; ne pas l'activer pour une démonstration ou une
  évaluation officielle sans le signaler explicitement.
- Le système ne fournit pas de conseil juridique personnalisé ; chaque
  réponse rappelle son caractère strictement informatif.

## Perspectives

- Renforcement du prompt de génération pour réduire les hallucinations
  résiduelles malgré un bon ancrage.
- Résolution de l'incompatibilité logicielle bloquant le reranking.
- Construction d'un jeu de questions de référence en arabe/darija et
  évaluation formelle de la couche multilingue déjà implémentée (BF7),
  selon le même protocole que le jeu français (rappel, précision des
  citations, abstention), avant de l'activer par défaut.
- Élargissement à d'autres corpus juridiques marocains.
- Validation par un spécialiste juridique, en remplacement du triage
  qualitatif rapide réalisé faute de temps.