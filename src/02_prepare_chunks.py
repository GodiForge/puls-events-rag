import html
import json
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

RAW_DIR = Path("data/raw")
PROCESSED_PATH = Path("data/processed/events_chunks.json")

DEPTS_CVL = {
    "18": "Cher",
    "28": "Eure-et-Loir",
    "36": "Indre",
    "37": "Indre-et-Loire",
    "41": "Loir-et-Cher",
    "45": "Loiret",
}
NOMS_DEPTS_CVL = {v.lower(): v for v in DEPTS_CVL.values()}


def clean_text(value) -> str:
    """Nettoie une chaîne ou une liste de mots-clés en supprimant le HTML et les espaces superflus."""
    if not value:
        return ""
    if isinstance(value, list):
        text = ", ".join(str(v).strip() for v in value if v)
    elif isinstance(value, dict):
        text = str(value.get("fr") or next(iter(value.values()), ""))
    else:
        text = str(value)
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_location(ev: dict) -> dict:
    """Extrait la commune réelle, le lieu, le département et la région (Centre-Val de Loire)."""
    ville = clean_text(ev.get("location_city"))
    lieu = clean_text(ev.get("location_name"))
    adresse = clean_text(ev.get("location_address"))
    postal_code = clean_text(ev.get("location_postalcode"))
    insee = clean_text(ev.get("location_insee"))
    departement = clean_text(ev.get("location_department"))
    region = clean_text(ev.get("location_region"))

    # Extraction du code postal et de la commune depuis l'adresse si location_city est None
    if adresse:
        match = re.search(
            r"\b((?:18|28|36|37|41|45)\d{3})\s+([A-ZÀ-Ÿa-zà-ÿ' -]{2,})",
            adresse,
        )
        if match:
            if not postal_code:
                postal_code = match.group(1)
            if not ville:
                ville = match.group(2).strip(" ,.-")

    # Déduction du département depuis le code postal ou le code INSEE
    dept_code = ""
    if len(postal_code) >= 2 and postal_code[:2] in DEPTS_CVL:
        dept_code = postal_code[:2]
    elif len(insee) >= 2 and insee[:2] in DEPTS_CVL:
        dept_code = insee[:2]

    if not departement and dept_code in DEPTS_CVL:
        departement = DEPTS_CVL[dept_code]
    elif departement.lower() in NOMS_DEPTS_CVL:
        departement = NOMS_DEPTS_CVL[departement.lower()]

    in_cvl = (
        "centre-val de loire" in region.lower()
        or dept_code in DEPTS_CVL
        or departement.lower() in NOMS_DEPTS_CVL
    )

    if in_cvl and not region:
        region = "Centre-Val de Loire"

    return {
        "ville": ville if ville else "Non précisée",
        "lieu": lieu if lieu else "Lieu non précisé",
        "adresse": adresse,
        "code_postal": postal_code,
        "departement": departement if departement else "Non précisé",
        "region": region if region else "Hors périmètre",
        "in_cvl": in_cvl,
    }


def extract_dates(ev: dict) -> tuple[str, str, str, datetime | None]:
    """Extrait date_debut, date_fin, le libellé lisible et un objet datetime UTC de référence."""
    begin_raw = clean_text(ev.get("firstdate_begin") or ev.get("lastdate_begin"))
    end_raw = clean_text(ev.get("lastdate_end") or ev.get("firstdate_end") or begin_raw)
    daterange_fr = clean_text(ev.get("daterange_fr"))

    date_debut = begin_raw[:10] if len(begin_raw) >= 10 else ""
    date_fin = end_raw[:10] if len(end_raw) >= 10 else date_debut

    dt_ref = None
    for candidate in (date_fin, date_debut):
        if candidate:
            try:
                dt_ref = datetime.strptime(candidate, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                break
            except ValueError:
                continue

    return date_debut, date_fin, daterange_fr, dt_ref


def main():
    raw_files = sorted(RAW_DIR.glob("*.json"))
    if not raw_files:
        raise FileNotFoundError("Aucun fichier JSON trouvé dans data/raw/. Exécutez d'abord python -m src.01_collect_openagenda.")

    raw_events = []
    for file_path in raw_files:
        with open(file_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            raw_events.extend(payload)
        elif isinstance(payload, dict):
            raw_events.extend(payload.get("results") or payload.get("events") or [])

    now = datetime.now(timezone.utc)
    min_date = now - timedelta(days=365)
    max_date = now + timedelta(days=366)

    seen_uids = set()
    doublons = 0
    hors_perimetre = 0
    clean_events = []

    for ev in raw_events:
        uid = clean_text(ev.get("uid"))
        if uid and uid in seen_uids:
            doublons += 1
            continue
        if uid:
            seen_uids.add(uid)

        titre = clean_text(ev.get("title_fr") or ev.get("title"))
        desc_courte = clean_text(ev.get("description_fr") or ev.get("description"))
        desc_longue = clean_text(ev.get("longdescription_fr") or ev.get("longDescription"))
        description = desc_longue if len(desc_longue) >= len(desc_courte) else desc_courte
        conditions = clean_text(ev.get("conditions_fr"))
        keywords = clean_text(ev.get("keywords_fr"))

        loc = extract_location(ev)
        date_debut, date_fin, daterange_fr, dt_ref = extract_dates(ev)

        if not titre or not description:
            hors_perimetre += 1
            continue
        if not loc["in_cvl"]:
            hors_perimetre += 1
            continue
        if dt_ref is not None and not (min_date <= dt_ref <= max_date):
            hors_perimetre += 1
            continue

        slug = clean_text(ev.get("slug")) or uid
        url = clean_text(ev.get("canonicalurl")) or f"https://openagenda.com/events/{slug}"

        clean_events.append({
            "uid": uid,
            "titre": titre,
            "description": description,
            "conditions": conditions,
            "keywords": keywords,
            "ville": loc["ville"],
            "lieu": loc["lieu"],
            "adresse": loc["adresse"],
            "code_postal": loc["code_postal"],
            "departement": loc["departement"],
            "region": loc["region"],
            "date_debut": date_debut or "Non précisée",
            "date_fin": date_fin or "Non précisée",
            "daterange_fr": daterange_fr,
            "url": url,
        })

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=650,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks_output = []
    for ev in clean_events:
        date_label = ev["daterange_fr"] if ev["daterange_fr"] else f"du {ev['date_debut']} au {ev['date_fin']}"
        extras = []
        if ev["conditions"]:
            extras.append(f"Tarifs / Conditions : {ev['conditions']}")
        if ev["keywords"]:
            extras.append(f"Thèmes : {ev['keywords']}")
        extra_str = (" | " + " | ".join(extras)) if extras else ""

        header_context = (
            f"Événement : {ev['titre']} | "
            f"Ville : {ev['ville']} ({ev['departement']}, {ev['region']}) | "
            f"Lieu : {ev['lieu']} | "
            f"Dates : {date_label}{extra_str}"
        )

        text_chunks = splitter.split_text(ev["description"])
        for idx, chunk_text in enumerate(text_chunks):
            chunks_output.append({
                "chunk_id": f"{ev['uid']}_{idx}",
                "text": f"{header_context}\nDescription : {chunk_text}",
                "metadata": {
                    "uid": ev["uid"],
                    "titre": ev["titre"],
                    "ville": ev["ville"],
                    "lieu": ev["lieu"],
                    "adresse": ev["adresse"],
                    "code_postal": ev["code_postal"],
                    "departement": ev["departement"],
                    "region": ev["region"],
                    "date_debut": ev["date_debut"],
                    "date_fin": ev["date_fin"],
                    "url": ev["url"],
                    "chunk_index": idx,
                },
            })

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks_output, f, ensure_ascii=False, indent=2)

    top_villes = Counter(ev["ville"] for ev in clean_events).most_common(10)
    repartition_depts = Counter(ev["departement"] for ev in clean_events).most_common()

    print("=== Rapport de nettoyage et chunking (Étape 1 — Schéma OpenDataSoft) ===")
    print(f"- Événements bruts lus          : {len(raw_events)}")
    print(f"- Doublons écartés              : {doublons}")
    print(f"- Incomplets / hors périmètre   : {hors_perimetre}")
    print(f"- Événements propres conservés  : {len(clean_events)}")
    print(f"- Nombre total de chunks créés  : {len(chunks_output)}")
    print("- Répartition par département (Centre-Val de Loire) :")
    for dept, count in repartition_depts:
        print(f"  - {dept:<25} : {count} événements")
    print("- Top 10 des villes représentées :")
    for ville, count in top_villes:
        print(f"  - {ville:<25} : {count} événements")
    print(f"\n[SUCCÈS] Chunks enregistrés dans : {PROCESSED_PATH.resolve()}")


if __name__ == "__main__":
    main()