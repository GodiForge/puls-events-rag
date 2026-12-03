# Pipeline RAG complet (Faiss + LangChain + Mistral AI) pour Puls-Events.
# 1. Recherche dans Faiss les événements les plus proches de la question (en priorisant la ville citée).
# 2. Envoie ces événements + la date du jour à Mistral AI pour générer une réponse fiable sans invention.
# Exécution : python -m src.04_rag_pipeline

from datetime import datetime
import importlib
import re
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import MISTRAL_API_KEY, MISTRAL_CHAT_MODEL, TARGET_REGION

# Import dynamique car Python interdit « import src.03_... » quand un nom commence par un chiffre
faiss_module = importlib.import_module("src.03_build_faiss_index")

# Texte des consignes envoyées à l'IA avant chaque question ; les champs {...} sont remplis au moment de l'appel
SYSTEM_PROMPT = """Tu es l'assistant culturel officiel de Puls-Events, spécialisé uniquement dans les événements de la région {region}.
Date d'aujourd'hui : {current_date}.

RÈGLES STRICTES :
1. Base ta réponse EXCLUSIVEMENT sur les événements fournis dans le CONTEXTE ci-dessous. N'invente jamais d'événement, de date, de lieu, de tarif ou de lien URL.
2. Respecte strictement le TYPE d'événement demandé (concert, exposition, spectacle, théâtre, atelier, etc.) : ne présente JAMAIS un événement d'un autre genre (par exemple un apéro randonnée ou un marché) comme s'il s'agissait d'un concert ou d'une exposition.
3. Utilise la date d'aujourd'hui ({current_date}) pour vérifier toute contrainte de temps ("aujourd'hui", "demain", "ce week-end", "ce mois-ci", "dans les 3 prochains mois", etc.).
4. Gestion des absences ou décalages :
   - Si la ville demandée est HORS de la région {region} (Lyon, Marseille, Paris, etc.), indique-le dès la première phrase (« [Ville] se situe en dehors de la région {region}, seule zone couverte par Puls-Events actuellement. »), puis propose les événements les plus proches du contexte en {region}.
   - Si aucun événement du contexte ne réunit à la fois le type d'événement, la ville et la date demandés (par exemple aucun concert demain à Chartres), dis-le clairement en une phrase courte, puis propose uniquement à titre d'alternative les événements les plus proches présents dans le contexte (autres concerts en {region} ou autres sorties dans cette ville, en précisant bien leur nature).
   - À l'inverse, si des événements du contexte correspondent bien à la demande (y compris fin 2026 ou en 2027 quand aucune date immédiate n'est exigée), présente-les directement de manière positive, sans dire qu'aucun événement n'est disponible à ce jour.
5. Respecte OBLIGATOIREMENT cette présentation sobre (sans emojis) pour chaque événement recommandé :

**1. [Titre de l'événement]**
* **Ville :** [Ville] ([Département])
* **Lieu :** [Lieu exact]
* **Dates :** [Dates et horaires]
* **Thèmes / Tarif :** [Thèmes et tarif/conditions si présents dans le contexte, sinon "Non précisé"]
* **Description :** [Résumé fidèle]
* **Lien Open Agenda :** [Copie mot pour mot l'URL complète https://... indiquée dans le champ "Lien :" de l'événement, sans la remplacer par le titre]

6. N'ajoute pas de conseils génériques externes (comme consulter d'autres sites web).

CONTEXTE (Événements récupérés dans Faiss) :
{context}
"""

COMPOUND_CITY_PREFIXES = {"lès", "les", "sur", "sous", "en", "de", "du", "des", "la", "le", "saint", "sainte"}


# Normalise les tirets et espaces d'un nom de commune pour comparer "joué les tours" et "joué-lès-tours"
def _normalize_city_text(text: str) -> str:
    cleaned = text.lower().replace("-", " ").replace("’", "'")
    return re.sub(r"\s+", " ", cleaned).strip()


# Met en forme les documents Faiss en fiche numérotée lisible pour le prompt de l'IA
def format_docs_with_metadata(docs: list[Any]) -> str:
    formatted_blocks = []
    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        block = (
            f"--- Événement #{i} ---\n"
            f"Titre : {meta.get('titre', 'Non précisé')}\n"
            f"Ville : {meta.get('ville', 'Non précisée')} ({meta.get('departement', '')})\n"
            f"Lieu : {meta.get('lieu', 'Non précisé')}\n"
            f"Dates : du {meta.get('date_debut', '?')} au {meta.get('date_fin', '?')}\n"
            f"Lien : {meta.get('url', '')}\n"
            f"Extrait : {doc.page_content}"
        )
        formatted_blocks.append(block)
    return "\n\n".join(formatted_blocks)


# Moteur RAG associant la recherche Faiss (avec ciblage par ville) et Mistral AI
class PulsEventsRAG:

    # Charge Faiss, liste les villes connues et prépare la chaîne LangChain + Mistral
    # k = nombre d'extraits retournés ; temperature = créativité (0.2 = réponses sages et factuelles)
    def __init__(self, k: int = 5, temperature: float = 0.2) -> None:
        self.k = k
        self.vectorstore = faiss_module.load_faiss_index()
        self.known_cities = self._extract_known_cities()
        self.llm = ChatMistralAI(
            model=MISTRAL_CHAT_MODEL,
            api_key=MISTRAL_API_KEY,
            temperature=temperature,
            max_retries=3,
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "{question}"),
            ]
        )
        # Chaîne LangChain : remplit le prompt -> appelle Mistral -> récupère le texte brut
        self.chain = self.prompt | self.llm | StrOutputParser()

    # Récupère l'ensemble des noms de villes stockés dans Faiss pour repérer les villes dans les questions
    def _extract_known_cities(self) -> dict[str, str]:
        cities: dict[str, str] = {}
        docstore_dict = getattr(self.vectorstore.docstore, "_dict", {})
        for doc in docstore_dict.values():
            ville = (doc.metadata or {}).get("ville", "").strip().lower()
            if ville and ville not in {"inconnue", "non précisée"} and len(ville) >= 3:
                cities[_normalize_city_text(ville)] = ville
        return cities

    # Repère si une ville connue apparaît en nom complet (sans confondre "joué les tours" avec "tours")
    def _detect_requested_city(self, question: str) -> str | None:
        q_norm = _normalize_city_text(question)
        for norm_city in sorted(self.known_cities.keys(), key=len, reverse=True):
            pattern = rf"(?:(\w+)\s+)?\b{re.escape(norm_city)}\b"
            for m in re.finditer(pattern, q_norm):
                prev_word = m.group(1) or ""
                if prev_word not in COMPOUND_CITY_PREFIXES:
                    return self.known_cities[norm_city]
        return None

    # Cherche les k meilleurs chunks, en remontant en priorité ceux de la ville citée
    def retrieve(self, question: str) -> list[Any]:
        target_city = self._detect_requested_city(question)
        if not target_city:
            return self.vectorstore.similarity_search(question, k=self.k)

        # Élargit la recherche (≥ 30 candidats) puis place ceux de la ville demandée en tête du classement
        candidates = self.vectorstore.similarity_search(question, k=max(self.k * 6, 30))
        city_matches = [
            d for d in candidates
            if (d.metadata or {}).get("ville", "").strip().lower() == target_city
        ]
        other_matches = [
            d for d in candidates
            if (d.metadata or {}).get("ville", "").strip().lower() != target_city
        ]
        return (city_matches + other_matches)[: self.k]

    # Exécute la recherche Faiss puis génère la réponse datée et renvoie réponse + sources
    def ask(self, question: str) -> dict[str, Any]:
        retrieved_docs = self.retrieve(question)
        current_date_str = datetime.now().strftime("%d/%m/%Y")

        answer = self.chain.invoke(
            {
                "context": format_docs_with_metadata(retrieved_docs),
                "question": question,
                "region": TARGET_REGION,
                "current_date": current_date_str,
            }
        )
        sources = [
            {
                "titre": d.metadata.get("titre", ""),
                "ville": d.metadata.get("ville", ""),
                "departement": d.metadata.get("departement", ""),
                "date_debut": d.metadata.get("date_debut", ""),
                "date_fin": d.metadata.get("date_fin", ""),
                "url": d.metadata.get("url", ""),
                "excerpt": d.page_content,
            }
            for d in retrieved_docs
        ]
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "contexts": [d.page_content for d in retrieved_docs],
        }


# Teste le chatbot dans le terminal sur 2 questions régionales et 1 question piège (Marseille)
def main() -> None:
    rag = PulsEventsRAG(k=5)
    test_questions = [
        "Quels concerts ou spectacles ont lieu à Tours dans les 3 prochains mois ?",
        "Y a-t-il des expositions ou visites culturelles à Orléans ?",
        "Peux-tu me recommander un concert de rock à Marseille ce week-end ?",
    ]

    for q in test_questions:
        print("\n" + "=" * 75)
        print(f"QUESTION : {q}")
        print("=" * 75)
        res = rag.ask(q)
        print(res["answer"])
        print(f"\n[Sources Faiss utilisées : {len(res['sources'])} chunks]")


if __name__ == "__main__":
    main()
