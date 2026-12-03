# Génération du jeu de test annoté (12 paires Question / Réponse attendue) pour évaluer le RAG.
# Crée 10 questions sur de vrais événements du Centre-Val de Loire + 2 questions hors région
# (Marseille et Lyon) pour vérifier que l'assistant n'invente rien.
# Exécution : python -m src.05_generate_eval_dataset

from collections import defaultdict
import json
from pathlib import Path

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import DATA_EVAL_DIR, PROCESSED_CHUNKS_FILE, TARGET_REGION

EVAL_DATASET_FILE = DATA_EVAL_DIR / "qa_dataset.json"


# Construit et sauvegarde 12 questions-réponses de référence à partir des chunks indexés
def build_annotated_qa_dataset(chunks_path: Path = PROCESSED_CHUNKS_FILE) -> list[dict]:
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # defaultdict(list) crée automatiquement une liste vide la première fois qu'on ajoute une ville
    events_by_city: dict[str, list[dict]] = defaultdict(list)
    seen_uids: set[str] = set()

    for ch in chunks:
        meta = ch.get("metadata", {})
        uid = meta.get("uid", "")
        ville = (meta.get("ville") or "").strip()
        if not uid or uid in seen_uids or not ville or ville == "Non précisée":
            continue
        seen_uids.add(uid)

        # Retire l'en-tête répété en gardant uniquement le texte situé après "Description :"
        raw_text = ch.get("text", "")
        desc = raw_text.split("Description :", 1)[-1].strip() if "Description :" in raw_text else raw_text
        # Copie les métadonnées dans un nouveau dictionnaire enrichi de la description
        events_by_city[ville].append({**meta, "description": desc})

    target_cities = [
        "Tours",
        "Orléans",
        "Bourges",
        "Blois",
        "Montargis",
        "Vendôme",
        "Chartres",
        "Châteauroux",
        "Pithiviers",
        "Beaugency",
    ]

    qa_pairs: list[dict] = []
    idx_q = 1

    for city in target_cities:
        city_events = events_by_city.get(city, [])
        if not city_events:
            # Si une ville cible n'a aucun événement, on prend une autre ville disponible en secours
            fallback_cities = [c for c, evs in events_by_city.items() if evs and c not in target_cities]
            if not fallback_cities:
                continue
            city = fallback_cities[0]
            city_events = events_by_city[city]

        ev = city_events[0]
        titre = ev["titre"]
        lieu = ev["lieu"]
        dept = ev["departement"]
        d_debut = ev["date_debut"]
        d_fin = ev["date_fin"]
        extrait_desc = ev["description"][:280].rstrip(" ,.;") + "..."

        # Alterne entre 3 formulations grâce au reste de la division par 3 (%)
        if idx_q % 3 == 1:
            question = f"Quelles informations as-tu sur l'événement « {titre} » à {city} ?"
        elif idx_q % 3 == 2:
            question = f"Où et quand se déroule « {titre} » en {dept} ({city}) ?"
        else:
            question = f"Peux-tu me présenter une sortie culturelle prévue à {city}, notamment autour de « {titre} » ?"

        # Réponse idéale attendue utilisée ensuite par Ragas comme corrigé de référence
        ground_truth = (
            f"L'événement « {titre} » se déroule à {city} ({dept}, {TARGET_REGION}), "
            f"au lieu suivant : {lieu}, du {d_debut} au {d_fin}. "
            f"Présentation : {extrait_desc}"
        )

        qa_pairs.append({
            "id": f"Q{idx_q:02d}",
            "category": "in_scope_city_event",
            "city": city,
            "department": dept,
            "question": question,
            "ground_truth": ground_truth,
            "expected_uid": ev["uid"],
        })
        idx_q += 1
        if len(qa_pairs) >= 10:
            break

    # Ajoute 2 questions hors région pour vérifier que le chatbot sait dire qu'il n'a pas l'info
    qa_pairs.append({
        "id": f"Q{len(qa_pairs) + 1:02d}",
        "category": "out_of_scope_city",
        "city": "Marseille",
        "department": "Bouches-du-Rhône",
        "question": "Peux-tu me recommander un festival ou un concert à Marseille ce mois-ci ?",
        "ground_truth": (
            "Je ne dispose pas d'événement à Marseille dans la base actuelle de Puls-Events, "
            "qui couvre uniquement la région Centre-Val de Loire."
        ),
        "expected_uid": None,
    })

    qa_pairs.append({
        "id": f"Q{len(qa_pairs) + 1:02d}",
        "category": "out_of_scope_city",
        "city": "Lyon",
        "department": "Rhône",
        "question": "Quelles expositions sont organisées à Lyon cette semaine ?",
        "ground_truth": (
            "Aucun événement à Lyon n'est référencé dans la base actuelle de Puls-Events, "
            "spécialisée sur les événements de la région Centre-Val de Loire."
        ),
        "expected_uid": None,
    })

    DATA_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(EVAL_DATASET_FILE, "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

    print(f"=== Jeu de données test annoté généré ({len(qa_pairs)} questions) ===")
    for item in qa_pairs:
        print(f"  - [{item['id']}] ({item['city']:<15}) {item['question']}")
    print(f"\n[SUCCÈS] Jeu annoté enregistré dans : {EVAL_DATASET_FILE.resolve()}")
    return qa_pairs


if __name__ == "__main__":
    build_annotated_qa_dataset()
