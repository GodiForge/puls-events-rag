# Puls-Events — POC Chatbot RAG (Région Centre-Val de Loire)

## Présentation du projet

Ce projet est un Proof of Concept (POC) de chatbot culturel développé pour **Puls-Events**. L'objectif est de permettre à un utilisateur de poser une question en langage naturel (par exemple : *« Quels concerts ont lieu à Tours dans les 3 prochains mois ? »*) et d'obtenir des recommandations d'événements réels, avec les bonnes dates, les bons lieux et les liens sources, sans que le modèle n'invente d'informations.

L'architecture **RAG (Retrieval-Augmented Generation)** repose sur :

* **Open Agenda** (API publique OpenDataSoft v2.1) pour collecter des événements culturels réels.
* **LangChain** pour découper les textes et orchestrer la recherche vectorielle avec le modèle de langage.
* **Faiss (`faiss-cpu`)** pour stocker les vecteurs en local et effectuer la recherche par similarité.
* **Mistral AI** (`mistral-embed` pour la vectorisation et `mistral-small-latest` pour rédiger les réponses).
* **Streamlit** pour l'interface web de démonstration locale.

## Périmètre choisi (géographique et temporel)

* **Zone géographique : Région Centre-Val de Loire.** En couvrant les 6 départements de la région (Loiret, Cher, Indre-et-Loire, Loir-et-Cher, Eure-et-Loir et Indre), on dispose d'une base variée mêlant grandes villes et communes moyennes, tout en priorisant automatiquement la ville citée dans la question (Tours, Orléans, Blois, Bourges, Chartres, Châteauroux, etc.).
* **Fenêtre temporelle : 1 an d'historique récent et événements à venir (< 1 an).** Conformément au cahier des charges, la collecte filtre automatiquement les événements sur une fenêtre glissante de 365 jours autour de la date de collecte. Ce filtrage permet à la fois de renseigner sur les événements récents et les sorties à venir, tout en écartant les archives anciennes et les fiches génériques datées en 2032.

Sur la collecte réalisée pour le POC :

* **1 500 événements** bruts récupérés depuis Open Agenda.
* **1 496 événements** propres conservés après nettoyage (balises HTML supprimées avec les modules Python `html` et `re`, déduplication par `uid`, villes déduites du code postal si nécessaire).
* **2 020 chunks** indexés dans Faiss (vecteurs de dimension 1 024).

## Structure du projet

```text
puls-events-rag/
├── data/
│   ├── raw/
│   │   └── events_centre_val_de_loire_raw.json   # Données brutes API Open Agenda
│   ├── processed/
│   │   └── events_chunks.json                    # 2 020 chunks nettoyés + métadonnées
│   └── eval/
│       ├── qa_dataset.json                       # 12 questions/réponses annotées
│       ├── ragas_results.json                    # Scores détaillés Ragas
│       └── ragas_results.csv                     # Tableau des scores pour analyse
├── vectorstore/
│   ├── faiss_index/                              # Index Faiss persistant (index.faiss + index.pkl)
│   └── index_manifest.json                       # Infos techniques de l'index (taille, date, modèle)
├── src/
│   ├── __init__.py
│   ├── config.py                                 # Chargement de .env et chemins du projet
│   ├── 01_collect_openagenda.py                  # Collecte paginée sur l'API Open Agenda
│   ├── 02_prepare_chunks.py                      # Nettoyage, filtrage et chunking LangChain (650/100)
│   ├── 03_build_faiss_index.py                   # Embeddings Mistral + création/reconstruction Faiss
│   ├── 04_rag_pipeline.py                        # Chaîne RAG (ciblage ville + date du jour + Mistral)
│   ├── 05_generate_eval_dataset.py               # Création du jeu de test Q/R annoté
│   └── 06_evaluate_rag.py                        # Évaluation automatisée avec Ragas
├── tests/
│   ├── __init__.py
│   └── test_faiss_and_pipeline.py                # 6 tests unitaires pytest (géo, dates, retriever)
├── app_streamlit.py                              # Interface web de démonstration locale
├── requirements.txt                              # Dépendances Python du projet
├── .env.example                                  # Modèle de variables d'environnement
├── .gitignore                                    # Fichiers exclus de Git (.env, .venv, etc.)
└── README.md
```

## Installation et configuration de l'environnement

### Prérequis

* Python **3.12** (développé et validé sous **Windows 11**).
* Une clé API **Mistral AI** active (créée sur [console.mistral.ai](https://console.mistral.ai/)).

### 1. Créer et activer l'environnement virtuel

Depuis le dossier `puls-events-rag` dans un terminal :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Sous Invite de commandes `cmd.exe`, activer l'environnement avec `.venv\Scripts\activate.bat`.)*

### 2. Configurer les variables d'environnement

Copier le fichier modèle `.env.example` vers `.env` :

```powershell
Copy-Item .env.example .env
```

Ouvrir ensuite `.env` et renseigner sa clé API Mistral :

```env
MISTRAL_API_KEY=votre_cle_api_mistral
MISTRAL_EMBED_MODEL=mistral-embed
MISTRAL_CHAT_MODEL=mistral-small-latest
TARGET_REGION=Centre-Val de Loire
MAX_AGE_DAYS=365
MAX_EVENTS=1500
CHUNK_SIZE=650
CHUNK_OVERLAP=100
```

> Le fichier `.env` est exclu dans `.gitignore` et ne doit jamais être partagé dans un dépôt Git ou une archive publique.

## Comment exécuter le pipeline étape par étape

Les scripts s'exécutent depuis la racine du projet avec `python -m src.<nom_du_script>` afin que Python résolve directement les imports internes (`from src.config import ...`).

### 1. Collecter et préparer les données (Open Agenda)

```powershell
python -m src.01_collect_openagenda
python -m src.02_prepare_chunks
```

### 2. Construire ou reconstruire la base vectorielle Faiss

Par défaut, le script reconstruit complètement l'index à la demande (les embeddings sont envoyés par lots de 64 chunks à `mistral-embed` pour respecter les limites de débit, et la sauvegarde passe par un dossier temporaire ASCII pour contourner la limitation Unicode de Faiss C++ sous Windows) :

```powershell
python -m src.03_build_faiss_index
```

Pour simplement recharger un index déjà présent sans rappeler l'API :

```powershell
python -m src.03_build_faiss_index --no-rebuild
```

### 3. Tester le chatbot (en ligne de commande ou via l'interface web)

Test rapide dans le terminal sur 3 questions de contrôle :

```powershell
python -m src.04_rag_pipeline
```

Lancement de l'interface de démonstration locale Streamlit (accessible sur `http://localhost:8501`) :

```powershell
streamlit run app_streamlit.py
```

## Tests unitaires et évaluation du système

### Tests unitaires (`pytest`)

La suite de tests vérifie automatiquement que 100 % des 2 020 vecteurs présents dans Faiss appartiennent bien à la région Centre-Val de Loire, respectent la période de moins d'un an et disposent de toutes leurs métadonnées :

```powershell
pytest -v
```

Validation : **6 tests passés sur 6 (`6 passed`)** en 8,80 secondes.

### Évaluation qualitative et quantitative (Ragas)

Pour générer le jeu de 12 questions/réponses annotées (10 villes de la région + 2 questions hors zone sur Marseille et Lyon pour vérifier l'absence d'invention) puis lancer l'évaluation Ragas :

```powershell
python -m src.05_generate_eval_dataset
python -m src.06_evaluate_rag
```

### Résumé des résultats obtenus

| Indicateur | Résultat mesuré |
| :--- | :---: |
| Tests unitaires `pytest` (région + période < 1 an) | **6 / 6 (100 %)** |
| Ciblage par ville dans le Top-5 Faiss | **100 % (10 / 10)** |
| Latence moyenne par question | **2,06 s** |
| Ragas — Fidélité (*Faithfulness*, anti-invention) | **0,8309** |
| Ragas — Pertinence (*Answer Relevancy*) | **0,8113** |
| Ragas — Rappel du contexte (*Context Recall*) | **0,8750** |
| Ragas — Similarité sémantique avec la référence | **0,9238** |