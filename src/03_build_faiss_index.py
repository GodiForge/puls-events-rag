"""Construction et persistance de la base vectorielle Faiss à partir des chunks Open Agenda."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
import time

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_mistralai import MistralAIEmbeddings

import sys
from pathlib import Path
ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import (
    MISTRAL_API_KEY,
    MISTRAL_EMBED_MODEL,
    PROCESSED_CHUNKS_FILE,
    TARGET_REGION,
    VECTORSTORE_DIR,
)

FAISS_INDEX_DIR = VECTORSTORE_DIR / "faiss_index"
MANIFEST_FILE = VECTORSTORE_DIR / "index_manifest.json"


def get_embeddings_model() -> MistralAIEmbeddings:
    """Initialise le modèle d'embeddings Mistral AI avec validation de la clé API.

    Returns:
        Instance configurée de MistralAIEmbeddings.

    Raises:
        ValueError: Si MISTRAL_API_KEY est absente ou non configurée.
    """
    if not MISTRAL_API_KEY or "VOTRE_CLE" in MISTRAL_API_KEY or "CHANGEZ_MOI" in MISTRAL_API_KEY:
        raise ValueError(
            "Clé MISTRAL_API_KEY manquante ou invalide dans le fichier .env."
        )

    return MistralAIEmbeddings(
        model=MISTRAL_EMBED_MODEL,
        api_key=MISTRAL_API_KEY,
        max_retries=5,
    )


def load_chunks_as_documents(chunks_path: Path = PROCESSED_CHUNKS_FILE) -> list[Document]:
    """Charge les chunks JSON pré-traités et les convertit en objets Document LangChain.

    Args:
        chunks_path: Chemin vers le fichier events_chunks.json.

    Returns:
        Liste d'objets Document prêts pour l'indexation vectorielle.
    """
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Fichier de chunks introuvable : {chunks_path}. Exécutez d'abord python -m src.02_prepare_chunks."
        )

    with open(chunks_path, "r", encoding="utf-8") as f:
        raw_chunks = json.load(f)

    documents: list[Document] = []
    for item in raw_chunks:
        metadata = dict(item.get("metadata", {}))
        metadata["chunk_id"] = item.get("chunk_id", "")
        documents.append(
            Document(
                page_content=item["text"],
                metadata=metadata,
            )
        )

    return documents


def _save_faiss_unicode_safe(vectorstore: FAISS, target_dir: Path) -> None:
    """Sauvegarde un index Faiss via un dossier temporaire ASCII pour éviter le bug Windows C++."""
    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="faiss_save_") as tmp_dir:
        vectorstore.save_local(tmp_dir)
        for file_path in Path(tmp_dir).iterdir():
            shutil.copy2(file_path, target_dir / file_path.name)


def _load_faiss_unicode_safe(target_dir: Path, embeddings: MistralAIEmbeddings) -> FAISS:
    """Charge un index Faiss via un dossier temporaire ASCII pour éviter le bug Windows C++."""
    with tempfile.TemporaryDirectory(prefix="faiss_load_") as tmp_dir:
        for file_path in target_dir.iterdir():
            if file_path.is_file():
                shutil.copy2(file_path, Path(tmp_dir) / file_path.name)
        return FAISS.load_local(
            tmp_dir,
            embeddings,
            allow_dangerous_deserialization=True,
        )


def build_faiss_index(
    force_rebuild: bool = True,
    batch_size: int = 64,
    index_dir: Path = FAISS_INDEX_DIR,
) -> FAISS:
    """Construit (ou reconstruit à la demande) l'index vectoriel Faiss et le sauvegarde sur disque.

    Args:
        force_rebuild: Si True, supprime et reconstruit intégralement l'index existant.
        batch_size: Nombre de chunks envoyés par lot à l'API Mistral Embeddings.
        index_dir: Répertoire de sauvegarde de l'index Faiss.

    Returns:
        Instance FAISS prête à être interrogée.
    """
    embeddings = get_embeddings_model()

    if index_dir.exists() and (index_dir / "index.faiss").exists() and not force_rebuild:
        print(f"Chargement de l'index Faiss existant depuis : {index_dir}")
        return _load_faiss_unicode_safe(index_dir, embeddings)

    if index_dir.exists() and force_rebuild:
        print(f"Reconstruction à la demande : suppression de l'ancien index dans {index_dir}...")
        shutil.rmtree(index_dir)

    documents = load_chunks_as_documents()
    total_docs = len(documents)
    if total_docs == 0:
        raise ValueError("Aucun document à indexer dans events_chunks.json.")

    print(f"=== Construction de l'index Faiss ({total_docs} chunks | modèle : {MISTRAL_EMBED_MODEL}) ===")
    start_time = time.perf_counter()

    vectorstore: FAISS | None = None
    for start_idx in range(0, total_docs, batch_size):
        batch = documents[start_idx : start_idx + batch_size]
        if vectorstore is None:
            vectorstore = FAISS.from_documents(batch, embeddings)
        else:
            vectorstore.add_documents(batch)

        processed = min(start_idx + batch_size, total_docs)
        pct = (processed / total_docs) * 100
        print(f"  -> Progression embeddings : {processed}/{total_docs} chunks ({pct:.1f}%)")

        if processed < total_docs:
            time.sleep(1.2)

    assert vectorstore is not None
    _save_faiss_unicode_safe(vectorstore, index_dir)

    elapsed = round(time.perf_counter() - start_time, 2)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_region": TARGET_REGION,
        "embedding_model": MISTRAL_EMBED_MODEL,
        "vector_dimension": vectorstore.index.d,
        "total_vectors": vectorstore.index.ntotal,
        "build_duration_seconds": elapsed,
    }
    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n[SUCCÈS] Index Faiss sauvegardé dans : {index_dir.resolve()}")
    print(
        f"- Vecteurs indexés : {vectorstore.index.ntotal} | "
        f"Dimension : {vectorstore.index.d} | Durée : {elapsed}s"
    )
    return vectorstore


def load_faiss_index(index_dir: Path = FAISS_INDEX_DIR) -> FAISS:
    """Charge l'index Faiss persistant depuis le disque (ou le construit s'il n'existe pas).

    Args:
        index_dir: Répertoire de stockage de l'index Faiss.

    Returns:
        Instance FAISS prête pour la recherche sémantique.
    """
    if not (index_dir / "index.faiss").exists():
        return build_faiss_index(force_rebuild=True, index_dir=index_dir)

    embeddings = get_embeddings_model()
    return _load_faiss_unicode_safe(index_dir, embeddings)


def main() -> None:
    """Point d'entrée CLI permettant de reconstruire l'index Faiss à la demande."""
    parser = argparse.ArgumentParser(
        description="Construit ou reconstruit l'index vectoriel Faiss pour Puls-Events."
    )
    parser.add_argument(
        "--no-rebuild",
        action="store_true",
        help="Charge l'index existant sans le reconstruire s'il est déjà présent.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Taille des lots d'embeddings envoyés à Mistral AI (défaut : 64).",
    )
    args = parser.parse_args()

    build_faiss_index(
        force_rebuild=not args.no_rebuild,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()