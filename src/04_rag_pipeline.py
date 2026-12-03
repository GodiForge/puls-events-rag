"""Pipeline RAG complet (Faiss + LangChain + Mistral AI) pour Puls-Events."""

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

faiss_module = importlib.import_module("src.03_build_faiss_index")

SYSTEM_PROMPT = """Tu es l'assistant culturel officiel de Puls-Events, spécialisé dans les événements de la région {region} datant de moins d'un an.
Date actuelle de référence : {current_date}.

RÈGLES STRICTES :
1. Utilise impérativement la date actuelle ({current_date}) pour interpréter toute référence temporelle relative ("ce week-end", "ce mois-ci", "dans les 3 prochains mois", "à venir", etc.).
2. Base ta réponse EXCLUSIVEMENT sur les événements fournis dans le CONTEXTE ci-dessous.
3. N'invente jamais d'événement, de date, de lieu, de tarif ou de lien URL.
4. Si aucun événement du contexte ne correspond exactement à la ville ou à la période demandée, indique-le clairement puis propose, s'il y en a dans le contexte, les événements les plus proches dans la région {region}.
5. Pour chaque événement recommandé, précise clairement : le titre, la ville (et le département), le lieu exact, les dates et un résumé fidèle.

CONTEXTE (Événements récupérés dans Faiss) :
{context}
"""


def format_docs_with_metadata(docs: list[Any]) -> str:
    """Formate les documents récupérés depuis Faiss avec leurs métadonnées structurées."""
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


class PulsEventsRAG:
    """Orchestrateur RAG associant le retriever Faiss (avec ciblage géographique) et Mistral AI."""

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
        self.chain = self.prompt | self.llm | StrOutputParser()

    def _extract_known_cities(self) -> set[str]:
        """Collecte l'ensemble des communes indexées dans Faiss pour le pré-filtrage."""
        cities: set[str] = set()
        docstore_dict = getattr(self.vectorstore.docstore, "_dict", {})
        for doc in docstore_dict.values():
            ville = (doc.metadata or {}).get("ville", "").strip().lower()
            if ville and ville not in {"inconnue", "non précisée"} and len(ville) >= 3:
                cities.add(ville)
        return cities

    def _detect_requested_city(self, question: str) -> str | None:
        """Détecte si une commune indexée est explicitement nommée dans la question."""
        q_lower = question.lower()
        for city in sorted(self.known_cities, key=len, reverse=True):
            if re.search(rf"\b{re.escape(city)}\b", q_lower):
                return city
        return None

    def retrieve(self, question: str) -> list[Any]:
        """Recherche les k chunks les plus pertinents en priorisant la commune demandée."""
        target_city = self._detect_requested_city(question)
        if not target_city:
            return self.vectorstore.similarity_search(question, k=self.k)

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

    def ask(self, question: str) -> dict[str, Any]:
        """Exécute la recherche sémantique puis génère une réponse contextualisée à la date du jour."""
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


def main() -> None:
    """Teste le pipeline RAG en ligne de commande sur trois requêtes de contrôle."""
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