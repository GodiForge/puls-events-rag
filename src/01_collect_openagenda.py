"""Collecte des événements culturels récents (< 1 an) en Centre-Val de Loire via Open Agenda."""

from datetime import datetime, timedelta, timezone
import json
import time
from typing import Any
import requests

import sys
from pathlib import Path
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

OPENAGENDA_PUBLIC_API_URL = (
    "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
    "evenements-publics-openagenda/records"
)


def parse_iso_date(date_str: str | None) -> datetime | None:
    """Convertit une chaîne de date ISO-8601 en objet datetime UTC.

    Args:
        date_str: Chaîne de caractères représentant une date ISO-8601.

    Returns:
        Un objet datetime timezone-aware en UTC, ou None si la date est invalide.
    """
    if not date_str:
        return None
    try:
        cleaned = date_str.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def is_within_region_and_timeframe(
    record: dict[str, Any],
    target_region: str,
    cutoff_date: datetime,
    max_future_date: datetime | None = None,
) -> bool:
    """Vérifie qu'un événement appartient à la région cible et respecte la fenêtre temporelle (< 1 an).

    Args:
        record: Dictionnaire représentant un enregistrement brut Open Agenda.
        target_region: Nom officiel de la région française ciblée.
        cutoff_date: Date minimale autorisée (J - 365 jours).
        max_future_date: Date maximale autorisée pour écarter les catalogues fictifs (ex. 2032).

    Returns:
        True si l'événement respecte les critères géographiques et temporels, False sinon.
    """
    region = (record.get("location_region") or "").strip().lower()
    if region != target_region.strip().lower():
        return False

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


def fetch_openagenda_events(
    target_region: str = TARGET_REGION,
    max_age_days: int = MAX_AGE_DAYS,
    max_events: int = MAX_EVENTS,
) -> list[dict[str, Any]]:
    """Interroge l'API publique Open Agenda avec filtrage ODSQL spatio-temporel et pagination.

    Args:
        target_region: Nom officiel de la région française ciblée.
        max_age_days: Ancienneté maximale en jours (365 par défaut).
        max_events: Nombre maximal d'événements à collecter.

    Returns:
        Liste de dictionnaires d'événements validés sur le périmètre cible.
    """
    now_utc = datetime.now(timezone.utc)
    cutoff_date = now_utc - timedelta(days=max_age_days)
    max_future_date = now_utc + timedelta(days=max_age_days)

    min_iso = cutoff_date.strftime("%Y-%m-%d")
    max_iso = max_future_date.strftime("%Y-%m-%d")
    safe_region = target_region.replace("'", "\\'")

    where_clause = (
        f"location_region = '{safe_region}' "
        f"AND lastdate_end >= '{min_iso}' "
        f"AND firstdate_begin <= '{max_iso}'"
    )

    collected: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    limit = 100
    offset = 0

    print(f"Interrogation Open Agenda | Région : {target_region} | Fenêtre : {min_iso} -> {max_iso}")

    while len(collected) < max_events:
        params = {
            "where": where_clause,
            "order_by": "firstdate_begin DESC",
            "limit": min(limit, max_events - len(collected)),
            "offset": offset,
        }
        response = requests.get(OPENAGENDA_PUBLIC_API_URL, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()

        records = payload.get("results", [])
        if not records:
            break

        for rec in records:
            uid = str(rec.get("uid") or "")
            if uid and uid in seen_uids:
                continue
            if is_within_region_and_timeframe(rec, target_region, cutoff_date, max_future_date):
                if uid:
                    seen_uids.add(uid)
                collected.append(rec)

        offset += len(records)
        total_count = payload.get("total_count", 0)
        if offset >= total_count:
            break

        time.sleep(0.15)

    return collected


def main() -> None:
    """Point d'entrée principal : collecte les événements et sauvegarde le JSON brut."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    events = fetch_openagenda_events()

    with open(RAW_EVENTS_FILE, "w", encoding="utf-8") as f:
        json.dump(events, f, ensure_ascii=False, indent=2)

    print(f"[SUCCÈS] {len(events)} événements réels collectés et sauvegardés dans : {RAW_EVENTS_FILE}")


if __name__ == "__main__":
    main()