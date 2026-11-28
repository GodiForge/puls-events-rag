# Puls-Events — POC Chatbot RAG (Région Centre-Val de Loire)

## Présentation du projet

Ce projet est un Proof of Concept (POC) de chatbot culturel développé pour **Puls-Events**. L'idée est de permettre à un utilisateur de poser une question en langage naturel (par exemple : *« Quels concerts ont lieu à Tours dans les 3 prochains mois ? »*) et d'obtenir des recommandations d'événements réels, avec les bonnes dates et les bons lieux, sans que le modèle n'invente d'informations.

Pour ça, j'ai mis en place une architecture **RAG (Retrieval-Augmented Generation)** qui s'appuie sur :
- **Open Agenda** (API publique OpenDataSoft) pour récupérer des événements culturels réels.
- **LangChain** pour découper les textes et relier la recherche vectorielle au modèle de langage.
- **Faiss (`faiss-cpu`)** pour stocker les vecteurs en local et faire la recherche par similarité.
- **Mistral AI** (`mistral-embed` pour la vectorisation et `mistral-small-latest` pour rédiger les réponses).
- **Streamlit** pour avoir une petite interface web simple lors de la démo.

---

## Périmètre choisi (géographique et temporel)

- **Zone géographique : Région Centre-Val de Loire.** Au départ, je voulais cibler uniquement la ville de Tours, mais le nombre d'événements disponibles sur la période était trop faible pour tester un vrai moteur de recherche sémantique. En élargissant à toute la région (les 6 départements : Loiret, Cher, Indre-et-Loire, Loir-et-Cher, Eure-et-Loir et Indre), on obtient une base beaucoup plus variée tout en pouvant répondre précisément sur Tours, Orléans, Blois, Bourges, Chartres ou Châteauroux.
- **Fenêtre temporelle : événements de moins d'un an.** La collecte filtre automatiquement la période glissante sur 1 an en arrière et 1 an à venir. Ce double filtrage permet aussi d'écarter des fiches génériques de catalogues qui étaient datées en 2032 dans l'API brute.

Sur la dernière collecte effectuée :
- **1 500 événements** bruts récupérés depuis Open Agenda.
- **1 496 événements** propres conservés après nettoyage (HTML supprimé, villes déduites du code postal quand le champ commune manquait).
- **2 020 chunks** indexés dans Faiss (vecteurs de dimension 1 024).

---

## Structure du projet

```text
puls-events-rag/
├── data/
│   ├── raw/
│   │   └── events_centre_val_de_loire_raw.json   # Données brutes API Open Agenda
│   ├── processed/
│   │   └── events_chunks.json                    # Chunks nettoyés + métadonnées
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
│   ├── 02_prepare_chunks.py                      # Nettoyage, filtrage et chunking LangChain
│   ├── 03_build_faiss_index.py                   # Embeddings Mistral + création/reconstruction Faiss
│   ├── 04_rag_pipeline.py                        # Chaîne RAG (ciblage ville + date du jour + Mistral)
│   ├── 05_generate_eval_dataset.py               # Création du jeu de test Q/R annoté
│   └── 06_evaluate_rag.py                        # Évaluation automatisée avec Ragas
├── tests/
│   └── test_faiss_and_pipeline.py                # 6 tests unitaires pytest (géo, dates, retriever)
├── app_streamlit.py                              # Interface web de démonstration locale
├── requirements.txt                              # Dépendances Python du projet
├── .env.example                                  # Modèle de variables d'environnement
├── .gitignore                                    # Fichiers exclus de Git (.env, .venv, etc.)
└── README.md
```

---

## Installation et configuration de l'environnement

### Prérequis
- Python **3.12** (testé sous Windows 10/11 avec PowerShell).
- Une clé API **Mistral AI** active (créée sur [console.mistral.ai](https://console.mistral.ai/)).

### 1. Créer et activer l'environnement virtuel

Depuis le dossier `puls-events-rag` dans un terminal PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Si PowerShell bloque l'activation du script, lancer une fois `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.)*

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
HF_HUB_DISABLE_SYMLINKS_WARNING=1
```

> Le fichier `.env` est volontairement ignoré dans `.gitignore` pour ne jamais exposer de clé API dans le dépôt Git.

---

## Comment exécuter le pipeline étape par étape

Les scripts s'exécutent depuis la racine du projet avec `python -m src.<nom_du_script>` afin que les imports internes fonctionnent proprement sous Windows.

### 1. Collecter et préparer les données (Open Agenda)

```powershell
python -m src.01_collect_openagenda
python -m src.02_prepare_chunks
```

### 2. Construire ou reconstruire la base vectorielle Faiss

Par défaut, le script reconstruit complètement l'index à la demande (les embeddings sont envoyés par lots de 64 chunks à Mistral pour respecter les limites de débit, et la sauvegarde passe par un dossier temporaire ASCII pour contourner le bug de Faiss sous Windows avec les chemins accentués) :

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

---

## Tests unitaires et évaluation du système

### Tests unitaires (`pytest`)

La suite de tests vérifie automatiquement que 100 % des 2 020 vecteurs présents dans Faiss appartiennent bien à la région Centre-Val de Loire, datent de moins d'un an et disposent de toutes leurs métadonnées :

```powershell
pytest -v
```

Résultat actuel : **6 tests passés sur 6** (en ~8,8 s).

### Évaluation qualitative et quantitative (Ragas)

Pour générer le jeu de 12 questions/réponses annotées (10 villes de la région + 2 questions hors zone sur Marseille et Lyon pour vérifier l'absence d'hallucination) puis lancer l'évaluation Ragas :

```powershell
python -m src.05_generate_eval_dataset
python -m src.06_evaluate_rag
```

### Résumé des résultats obtenus

| Indicateur | Résultat mesuré |
| :--- | :---: |
| Tests unitaires `pytest` (géo + dates < 1 an) | **6 / 6 (100 %)** |
| Hit Rate@5 géographique (commune retrouvée dans le Top 5) | **100 %** |
| Latence moyenne par question | **2,06 s** |
| Ragas — Faithfulness (fidélité au contexte) | **0,8309** |
| Ragas — Answer Relevancy (pertinence de la réponse) | **0,8113** |
| Ragas — Context Recall (rappel des informations utiles) | **0,8750** |
| Ragas — Answer Similarity (similarité avec la référence) | **0,9238** |