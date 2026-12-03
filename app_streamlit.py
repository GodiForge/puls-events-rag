"""Interface de démonstration Streamlit pour le POC RAG Puls-Events."""

import importlib
import json
import streamlit as st

from src.config import TARGET_REGION, VECTORSTORE_DIR

rag_module = importlib.import_module("src.04_rag_pipeline")
MANIFEST_PATH = VECTORSTORE_DIR / "index_manifest.json"

st.set_page_config(
    page_title="Puls-Events — Assistant Culturel RAG",
    page_icon="🎭",
    layout="wide",
)

st.title(f"🎭 Puls-Events — Recommandation culturelle ({TARGET_REGION})")
st.caption("Architecture RAG : Open Agenda · LangChain · Faiss · Mistral AI")


@st.cache_resource
def load_rag_engine(k: int):
    return rag_module.PulsEventsRAG(k=k)


with st.sidebar:
    st.header("Paramètres du système RAG")
    k_docs = st.slider("Nombre de chunks récupérés (Top-K Faiss)", min_value=2, max_value=10, value=5)
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        st.success("Base vectorielle Faiss active")
        st.metric("Vecteurs indexés", manifest.get("total_vectors", "N/A"))
        st.metric("Dimension embeddings", manifest.get("vector_dimension", "N/A"))
        st.text(f"Modèle : {manifest.get('embedding_model', '')}")

rag_engine = load_rag_engine(k_docs)

# Mémoire de session pour éviter que le champ texte ne s'efface au premier appui sur Entrée
if "user_query" not in st.session_state:
    st.session_state.user_query = ""


def set_example_query(question_text: str) -> None:
    st.session_state.user_query = question_text


exemples = [
    "Quels événements culturels ou concerts ont lieu à Tours ?",
    "Idées de sorties en famille ou expositions à Orléans ?",
    "Que faire du côté de Blois, Chartres ou Bourges ?",
]
cols = st.columns(len(exemples))
for idx, ex in enumerate(exemples):
    cols[idx].button(
        ex,
        key=f"btn_exemple_{idx}",
        on_click=set_example_query,
        args=(ex,),
        use_container_width=True,
    )

user_query = st.text_input(
    "Posez votre question sur les événements culturels en Centre-Val de Loire :",
    key="user_query",
    placeholder="Ex : Y a-t-il un concert ou une exposition à Tours ce mois-ci ?",
)

if user_query.strip():
    with st.spinner("Recherche sémantique dans Faiss et génération Mistral en cours..."):
        result = rag_engine.ask(user_query.strip())

    st.subheader("Réponse de l'assistant Puls-Events")
    st.markdown(result["answer"])

    with st.expander(f"🔍 Voir les {len(result['sources'])} sources Faiss utilisées"):
        for i, src in enumerate(result["sources"], start=1):
            st.markdown(
                f"**{i}. {src['titre']}** — {src['ville']} ({src['departement']}) | "
                f"Du `{src['date_debut']}` au `{src['date_fin']}`"
            )
            if src.get("url"):
                st.markdown(f"[Fiche Open Agenda]({src['url']})")
            st.caption(src["excerpt"])
