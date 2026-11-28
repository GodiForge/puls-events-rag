"""Tests unitaires de validation spatio-temporelle de la base Faiss et du pipeline RAG."""

from datetime import datetime, timedelta, timezone
import importlib
from pathlib import Path
import tempfile

import pytest

from src.config import (
    CENTRE_VAL_DE_LOIRE_DEPARTMENTS,
    MAX_AGE_DAYS,
    TARGET_REGION,
)

collect_module = importlib.import_module("src.01_collect_openagenda")
faiss_module = importlib.import_module("src.03_build_faiss_index")
rag_module = importlib.import_module("src.04_rag_pipeline")


@pytest.fixture(scope="module")
def loaded_vectorstore():
    """Charge l'index Faiss persistant du projet une seule fois pour toute la suite de tests."""
    assert (faiss_module.FAISS_INDEX_DIR / "index.faiss").exists(), (
        "L'index Faiss est introuvable. Exécutez d'abord python -m src.03_build_faiss_index."
    )
    return faiss_module.load_faiss_index()


def test_faiss_index_not_empty_and_dimension(loaded_vectorstore):
    """Vérifie que la base vectorielle Faiss est peuplée avec la dimension Mistral (1024)."""
    assert loaded_vectorstore.index.ntotal > 0, "L'index Faiss ne contient aucun vecteur."
    assert loaded_vectorstore.index.d == 1024, (
        f"Dimension attendue : 1024 (mistral-embed), obtenue : {loaded_vectorstore.index.d}"
    )


def test_all_indexed_documents_in_target_region(loaded_vectorstore):
    """Vérifie que 100 % des chunks indexés dans Faiss appartiennent au Centre-Val de Loire."""
    docstore_dict = getattr(loaded_vectorstore.docstore, "_dict", {})
    assert len(docstore_dict) > 0, "Le docstore Faiss est vide."

    valid_departments = set(CENTRE_VAL_DE_LOIRE_DEPARTMENTS.values())
    invalid_records = []

    for doc_id, doc in docstore_dict.items():
        meta = doc.metadata or {}
        region = (meta.get("region") or "").strip()
        dept = (meta.get("departement") or "").strip()

        if region.lower() != TARGET_REGION.lower() or dept not in valid_departments:
            invalid_records.append((doc_id, region, dept, meta.get("ville")))

    assert len(invalid_records) == 0, (
        f"{len(invalid_records)} chunk(s) hors de la région '{TARGET_REGION}' détecté(s) : "
        f"{invalid_records[:5]}"
    )


def test_all_indexed_documents_within_one_year(loaded_vectorstore):
    """Vérifie que 100 % des événements indexés dans Faiss datent de moins d'un an."""
    docstore_dict = getattr(loaded_vectorstore.docstore, "_dict", {})
    now = datetime.now(timezone.utc)
    min_allowed = now - timedelta(days=MAX_AGE_DAYS + 1)
    max_allowed = now + timedelta(days=MAX_AGE_DAYS + 2)

    out_of_timeframe = []

    for doc_id, doc in docstore_dict.items():
        meta = doc.metadata or {}
        date_fin = meta.get("date_fin") or ""
        date_debut = meta.get("date_debut") or ""

        dt_ref = None
        for candidate in (date_fin, date_debut):
            if candidate and candidate != "Non précisée":
                try:
                    dt_ref = datetime.strptime(candidate[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    break
                except ValueError:
                    continue

        if dt_ref is not None and not (min_allowed <= dt_ref <= max_allowed):
            out_of_timeframe.append((doc_id, meta.get("titre"), date_debut, date_fin))

    assert len(out_of_timeframe) == 0, (
        f"{len(out_of_timeframe)} événement(s) hors fenêtre (< 1 an) détecté(s) : "
        f"{out_of_timeframe[:5]}"
    )


def test_all_indexed_documents_have_required_metadata(loaded_vectorstore):
    """Vérifie l'intégrité des champs de métadonnées indispensables aux recommandations."""
    docstore_dict = getattr(loaded_vectorstore.docstore, "_dict", {})
    required_keys = {"uid", "titre", "ville", "departement", "region", "date_debut", "date_fin"}

    for doc_id, doc in docstore_dict.items():
        assert doc.page_content and len(doc.page_content.strip()) > 20, (
            f"Contenu textuel vide ou trop court pour {doc_id}"
        )
        missing = required_keys - set((doc.metadata or {}).keys())
        assert not missing, f"Métadonnées manquantes {missing} sur le document {doc_id}"


def test_spatio_temporal_filter_edge_cases():
    """Teste unitairement le rejet des événements hors région ou hors fenêtre temporelle."""
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=365)
    max_future = now + timedelta(days=365)

    valid_event = {
        "location_region": "Centre-Val de Loire",
        "firstdate_begin": (now + timedelta(days=10)).isoformat(),
        "lastdate_end": (now + timedelta(days=10)).isoformat(),
    }
    wrong_region_event = {
        "location_region": "Île-de-France",
        "firstdate_begin": (now + timedelta(days=10)).isoformat(),
        "lastdate_end": (now + timedelta(days=10)).isoformat(),
    }
    too_old_event = {
        "location_region": "Centre-Val de Loire",
        "firstdate_begin": (now - timedelta(days=400)).isoformat(),
        "lastdate_end": (now - timedelta(days=395)).isoformat(),
    }
    placeholder_2032_event = {
        "location_region": "Centre-Val de Loire",
        "firstdate_begin": "2032-01-01T01:00:00+00:00",
        "lastdate_end": "2032-01-01T03:00:00+00:00",
    }

    assert collect_module.is_within_region_and_timeframe(valid_event, "Centre-Val de Loire", cutoff, max_future) is True
    assert collect_module.is_within_region_and_timeframe(wrong_region_event, "Centre-Val de Loire", cutoff, max_future) is False
    assert collect_module.is_within_region_and_timeframe(too_old_event, "Centre-Val de Loire", cutoff, max_future) is False
    assert collect_module.is_within_region_and_timeframe(placeholder_2032_event, "Centre-Val de Loire", cutoff, max_future) is False


def test_retriever_prioritizes_requested_city():
    """Vérifie que le retriever priorise les événements de la commune citée dans la question."""
    rag = rag_module.PulsEventsRAG(k=5)
    docs = rag.retrieve("Quels spectacles ou concerts ont lieu à Tours ?")
    assert len(docs) == 5
    top_cities = [(d.metadata or {}).get("ville", "").lower() for d in docs]
    assert "tours" in top_cities, f"Aucun événement à Tours remonté dans le Top-5 : {top_cities}"