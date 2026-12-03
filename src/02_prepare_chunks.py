# Nettoyage, filtrage et découpage en morceaux (chunks) des événements Open Agenda.
# Lit les fichiers bruts de data/raw/, retire le HTML et les doublons, complète la localisation,
# découpe les longues descriptions en morceaux avec un en-tête commun, et écrit data/processed/events_chunks.json.
# Exécution : python -m src.02_prepare_chunks

import html
import json
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Compatibilité selon la version de LangChain installée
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
# Index minuscule -> nom officiel pour corriger la casse (ex: "indre" -> "Indre")
NOMS_DEPTS_CVL = {v.lower(): v for v in DEPTS_CVL.values()}


# Convertit un champ brut (texte, liste ou dict multilingue) en texte propre sans HTML
def clean_text(value) -> str:
    if not value:
        return ""
    if isinstance(value, list):
        text = ", ".join(str(v).strip() for v in value if v)
    elif isinstance(value, dict):
        text = str(value.get("fr") or next(iter(value.values()), ""))
    else:
        text = str(value)
    # Décode les codes HTML (&eacute; -> é), supprime les balises <...> et réduit les espaces multiples
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# Extrait la ville, le lieu, le département et vérifie l'appartenance au Centre-Val de Loire
def extract_location(ev: dict) -> dict:
    ville = clean_text(ev.get("location_city"))
    lieu = clean_text(ev.get("location_name"))
    adresse = clean_text(ev.get("location_address"))
    postal_code = clean_text(ev.get("location_postalcode"))
    insee = clean_text(ev.get("location_insee"))
    departement = clean_text(ev.get("location_department"))
    region = clean_text(ev.get("location_region"))

    # Si la ville ou le code postal manque, tente de les lire dans l'adresse (ex: "37000 Tours")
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

    # Déduit le code département à partir des 2 premiers chiffres du code postal ou du code INSEE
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


# Extrait date_debut, date_fin (AAAA-MM-JJ), le libellé lisible et une date UTC comparable
def extract_dates(ev: dict) -> tuple[str, str, str, datetime | None]:
    begin_raw = clean_text(ev.get("firstdate_begin") or ev.get("lastdate_begin"))
    end_raw = clean_text(ev.get("lastdate_end") or ev.get("firstdate_end") or begin_raw)
    daterange_fr = clean_text(ev.get("daterange_fr"))

    # Garde uniquement la partie date "AAAA-MM-JJ" (10 premiers caractères)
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


# Charge les JSON bruts, nettoie et filtre les événements, puis génère events_chunks.json
def main():
    raw_files = sorted(RAW_DIR.glob("*.json"))
    if not raw_files:
        raise FileNotFoundError("Aucun fichier JSON trouvé dans data/raw/. Exécutez d'abord python -m src.01_collect_openagenda.")

    # Charge les événements quel que soit le format racine du JSON (liste directe ou dict avec clé results/events)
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

    # 1) Nettoyage, déduplication et filtrage géographique/temporel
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
        # Privilégie la description la plus complète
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

    # 2) Découpage des descriptions en morceaux de 650 caractères (100 de recouvrement)
    # Coupe en priorité sur les paragraphes, puis retours à la ligne, puis fins de phrases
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

        # En-tête ajouté à chaque morceau pour que l'IA connaisse toujours le titre, la ville et les dates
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

    # 3) Sauvegarde et bilan statistique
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
