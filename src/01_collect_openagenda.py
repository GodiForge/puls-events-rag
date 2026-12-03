# Collecte des événements culturels récents (< 1 an) en Centre-Val de Loire via Open Agenda.
# Interroge l'API publique OpenDataSoft page par page, filtre la région et la période,
# puis sauvegarde le JSON brut dans data/raw/.
# Exécution : python -m src.01_collect_openagenda

from datetime import datetime, timedelta, timezone
import json
import time
from typing import Any
import requests

import sys
from pathlib import Path

# Ajoute la racine du projet pour importer src.config même si le script est lancé directement
ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import (
    DATA_RAW_DIR,
    MAX_AGE_DAYS,
    MAX_EVENTS,
    RAW_EVENTS_FILE,
    TARGET_REGION,
)

# Endpoint de l'API publique OpenDataSoft renvoyant les événements Open Agenda au format JSON
OPENAGENDA_PUBLIC_API_URL = (
    "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
    "evenements-publics-openagenda/records"
)


# Convertit une date texte (ISO-8601) en objet datetime comparable sur le fuseau UTC (ou None si invalide)
def parse_iso_date(date_str: str | None) -> datetime | None:
    if not date_str:
        return None
    try:
        # Remplace 'Z' (marqueur UTC) par '+00:00' pour compatibilité avec fromisoformat()
        cleaned = date_str.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


# Vérifie en local qu'un événement appartient à la région cible et respecte la fenêtre (< 1 an)
# max_future_date permet aussi d'écarter les fiches fictives datées très loin (ex : 2032)
def is_within_region_and_timeframe(
    record: dict[str, Any],
    target_region: str,
    cutoff_date: datetime,
    max_future_date: datetime | None = None,
) -> bool:
    # Compare les régions sans tenir compte des espaces ou majuscules ; 'or ""' évite un plantage si None
    region = (record.get("location_region") or "").strip().lower()
    if region != target_region.strip().lower():
        return False

    # Prend la date de fin (ou de début si absente) et inversement pour avoir les deux bornes
    event_end = parse_iso_date(record.get("lastdate_end")) or parse_iso_date(
        record.get("firstdate_begin")
    )
    event_begin = parse_iso_date(record.get("firstdate_begin")) or event_end

    if event_end is None or event_begin is None:
        return False

    if event_end < cutoff_date:
        return False

    if max_future_date is not None and event_begin > max_future_date:
        return False

    return True


# Interroge l'API Open Agenda par pages de 100 résultats avec filtre géographique et temporel
def fetch_openagenda_events(
    target_region: str = TARGET_REGION,
    max_age_days: int = MAX_AGE_DAYS,
    max_events: int = MAX_EVENTS,
) -> list[dict[str, Any]]:
    now_utc = datetime.now(timezone.utc)
    cutoff_date = now_utc - timedelta(days=max_age_days)
    max_future_date = now_utc + timedelta(days=max_age_days)

    min_iso = cutoff_date.strftime("%Y-%m-%d")
    max_iso = max_future_date.strftime("%Y-%m-%d")
    # Échappe les apostrophes éventuelles pour ne pas casser la requête filtre ODSQL
    safe_region = target_region.replace("'", "\\'")

    where_clause = (
        f"location_region = '{safe_region}' "
        f"AND lastdate_end >= '{min_iso}' "
        f"AND firstdate_begin <= '{max_iso}'"
    )

    collected: list[dict[str, Any]] = []
    seen_uids: set[str] = set()  # Mémorise les identifiants déjà vus pour éviter les doublons
    limit = 100                   # Nombre max d'événements renvoyés par appel API
    offset = 0                    # Curseur de pagination (avance de 100 en 100)

    print(f"Interrogation Open Agenda | Région : {target_region} | Fenêtre : {min_iso} -> {max_iso}")

    while len(collected) < max_events:
        params = {
            "where": where_clause,
            "order_by": "firstdate_begin DESC",
            "limit": min(limit, max_events - len(collected)),
            "offset": offset,
        }
        response = requests.get(OPENAGENDA_PUBLIC_API_URL, params=params, timeout=30)
        response.raise_for_status()  # Arrête le script immédiatement si le serveur renvoie une erreur HTTP
        payload = response.json()

        records = payload.get("results", [])
        if not records:
            break

        for rec in records:
            uid = str(rec.get("uid") or "")
            if uid and uid in seen_uids:
                continue
            # Double vérification locale des critères avant d'ajouter l'événement
            if is_within_region_and_timeframe(rec, target_region, cutoff_date, max_future_date):
                if uid:
                    seen_uids.add(uid)
                collected.append(rec)

        offset += len(records)
        total_count = payload.get("total_count", 0)
        if offset >= total_count:
            break

        # Courte pause pour ne pas surcharger le serveur OpenDataSoft
        time.sleep(0.15)

    return collected


# Collecte les événements et les enregistre dans le fichier JSON brut
def main() -> None:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    events = fetch_openagenda_events()

    # ensure_ascii=False conserve les accents lisibles ; indent=2 formate le fichier proprement
    with open(RAW_EVENTS_FILE, "w", encoding="utf-8") as f:
        json.dump(events, f, ensure_ascii=False, indent=2)

    print(f"[SUCCÈS] {len(events)} événements réels collectés et sauvegardés dans : {RAW_EVENTS_FILE}")


# N'exécute main() que si le script est lancé directement (pas lors d'un import par les tests)
if __name__ == "__main__":
    main()
