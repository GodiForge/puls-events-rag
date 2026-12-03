# Configuration centralisée du projet RAG Puls-Events (chemins, périmètre, chunking et API Mistral).

import os
from pathlib import Path
from dotenv import load_dotenv

# Remonte à la racine du projet (src/config.py -> puls-events-rag/) et charge les variables du fichier .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Dossiers de travail et fichiers principaux produits par le pipeline
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATA_EVAL_DIR = PROJECT_ROOT / "data" / "eval"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

RAW_EVENTS_FILE = DATA_RAW_DIR / "events_centre_val_de_loire_raw.json"
PROCESSED_CHUNKS_FILE = DATA_PROCESSED_DIR / "events_chunks.json"

# Périmètre géographique et temporel (lu depuis .env, sinon valeurs par défaut ; int() convertit le texte en nombre)
TARGET_REGION = os.getenv("TARGET_REGION", "Centre-Val de Loire")
MAX_AGE_DAYS = int(os.getenv("MAX_AGE_DAYS", "365"))
MAX_EVENTS = int(os.getenv("MAX_EVENTS", "1500"))

# Correspondance numéro de département -> nom officiel (sert à déduire le département depuis le code postal)
CENTRE_VAL_DE_LOIRE_DEPARTMENTS = {
    "18": "Cher",
    "28": "Eure-et-Loir",
    "36": "Indre",
    "37": "Indre-et-Loire",
    "41": "Loir-et-Cher",
    "45": "Loiret",
}

# Découpage des descriptions : morceaux de 650 caractères avec 100 caractères communs pour ne pas couper les phrases
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "650"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# Clé API et noms des modèles Mistral AI (vectorisation pour la recherche + LLM pour rédiger les réponses)
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
MISTRAL_EMBED_MODEL = os.getenv("MISTRAL_EMBED_MODEL", "mistral-embed")
MISTRAL_CHAT_MODEL = os.getenv("MISTRAL_CHAT_MODEL", "mistral-small-latest")
