"""Évaluation quantitative et qualitative du pipeline RAG Puls-Events avec Ragas et Mistral AI."""

import asyncio
import importlib
import json
import math
import time
import pandas as pd

from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextRecall,
    Faithfulness,
    SemanticSimilarity,
)

import sys
from pathlib import Path
ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import (
    DATA_EVAL_DIR,
    MISTRAL_API_KEY,
    MISTRAL_CHAT_MODEL,
    MISTRAL_EMBED_MODEL,
)

rag_module = importlib.import_module("src.04_rag_pipeline")
dataset_module = importlib.import_module("src.05_generate_eval_dataset")

EVAL_DATASET_FILE = DATA_EVAL_DIR / "qa_dataset.json"
RESULTS_JSON_FILE = DATA_EVAL_DIR / "ragas_results.json"
RESULTS_CSV_FILE = DATA_EVAL_DIR / "ragas_results.csv"


def get_mistral_ragas_judges():
    """Initialise le client asynchrone, le LLM et les embeddings Mistral pour Ragas."""
    client = AsyncOpenAI(
        api_key=MISTRAL_API_KEY,
        base_url="https://api.mistral.ai/v1",
    )
    judge_llm = llm_factory(MISTRAL_CHAT_MODEL, client=client)
    judge_embeddings = OpenAIEmbeddings(client=client, model=MISTRAL_EMBED_MODEL)
    return client, judge_llm, judge_embeddings


async def _safe_ascore(metric_call, **kwargs) -> float | None:
    """Exécute un appel asynchrone de métrique Ragas et retourne un flottant arrondi."""
    res = await metric_call.ascore(**kwargs)
    val = float(res.value)
    return round(val, 4) if not math.isnan(val) else None


async def _score_records_async(records: list[dict]) -> list[dict]:
    """Calcule les 4 métriques Ragas de manière asynchrone sur l'ensemble des enregistrements."""
    client, judge_llm, judge_embeddings = get_mistral_ragas_judges()
    try:
        m_faith = Faithfulness(llm=judge_llm)
        m_rel = AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings, strictness=2)
        m_recall = ContextRecall(llm=judge_llm)
        m_sim = SemanticSimilarity(embeddings=judge_embeddings)

        for rec in records:
            rec["faithfulness"] = await _safe_ascore(
                m_faith,
                user_input=rec["user_input"],
                response=rec["response"],
                retrieved_contexts=rec["retrieved_contexts"],
            )
            rec["answer_relevancy"] = await _safe_ascore(
                m_rel,
                user_input=rec["user_input"],
                response=rec["response"],
            )
            rec["context_recall"] = await _safe_ascore(
                m_recall,
                user_input=rec["user_input"],
                retrieved_contexts=rec["retrieved_contexts"],
                reference=rec["reference"],
            )
            rec["answer_similarity"] = await _safe_ascore(
                m_sim,
                response=rec["response"],
                reference=rec["reference"],
            )
            print(
                f"  -> [{rec['id']}] Faith={rec['faithfulness']} | Rel={rec['answer_relevancy']} | "
                f"Recall={rec['context_recall']} | Sim={rec['answer_similarity']}"
            )
            await asyncio.sleep(0.5)
        return records
    finally:
        await client.close()


def run_rag_evaluation() -> dict:
    """Exécute le pipeline RAG sur le jeu annoté et calcule les 4 métriques Ragas."""
    if not EVAL_DATASET_FILE.exists():
        dataset_module.build_annotated_qa_dataset()

    with open(EVAL_DATASET_FILE, "r", encoding="utf-8") as f:
        qa_items = json.load(f)

    print(f"=== 1/2 Exécution du pipeline RAG sur {len(qa_items)} questions annotées ===")
    rag = rag_module.PulsEventsRAG(k=5, temperature=0.1)

    records = []
    latencies = []
    retrieval_hits = 0
    in_scope_total = 0

    for item in qa_items:
        q = item["question"]
        gt = item["ground_truth"]
        expected_city = (item.get("city") or "").lower()

        t0 = time.perf_counter()
        result = rag.ask(q)
        latency_s = round(time.perf_counter() - t0, 2)
        latencies.append(latency_s)

        if item["category"] == "in_scope_city_event":
            in_scope_total += 1
            retrieved_cities = [(s.get("ville") or "").lower() for s in result["sources"]]
            if expected_city in retrieved_cities:
                retrieval_hits += 1

        records.append({
            "id": item["id"],
            "category": item["category"],
            "city": item["city"],
            "user_input": q,
            "response": result["answer"],
            "retrieved_contexts": result["contexts"],
            "reference": gt,
            "latency_seconds": latency_s,
        })
        print(f"  -> [{item['id']}] Réponse générée en {latency_s}s ({item['city']})")
        time.sleep(0.6)

    hit_rate = round((retrieval_hits / in_scope_total) * 100, 1) if in_scope_total else 0.0
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    print(f"\n=== 2/2 Évaluation des métriques Ragas via Mistral AI ({MISTRAL_CHAT_MODEL}) ===")
    records = asyncio.run(_score_records_async(records))

    df_full = pd.DataFrame(records)
    metric_cols = ["faithfulness", "answer_relevancy", "context_recall", "answer_similarity"]
    summary_scores = {
        col: round(float(df_full[col].dropna().mean()), 4)
        for col in metric_cols
    }

    summary_payload = {
        "total_questions": len(records),
        "in_scope_questions": in_scope_total,
        "retrieval_city_hit_rate_pct": hit_rate,
        "average_latency_seconds": avg_latency,
        "ragas_mean_scores": summary_scores,
        "details": df_full.to_dict(orient="records"),
    }

    DATA_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    df_full.drop(columns=["retrieved_contexts"], errors="ignore").to_csv(
        RESULTS_CSV_FILE, index=False, encoding="utf-8-sig"
    )

    print("\n" + "=" * 70)
    print("RÉSULTATS GLOBAUX DE L'ÉVALUATION RAG (PULS-EVENTS)")
    print("=" * 70)
    print(f"- Questions évaluées            : {len(records)} (dont {in_scope_total} ciblées CVL + 2 hors périmètre)")
    print(f"- Hit Rate@5 géographique       : {hit_rate} %")
    print(f"- Latence moyenne par requête   : {avg_latency} s")
    for k_name, v_score in summary_scores.items():
        print(f"- Ragas {k_name:<23} : {v_score:.4f}")
    print("=" * 70)
    print(f"[SUCCÈS] Rapport JSON : {RESULTS_JSON_FILE.resolve()}")
    print(f"[SUCCÈS] Rapport CSV  : {RESULTS_CSV_FILE.resolve()}")
    return summary_payload


if __name__ == "__main__":
    run_rag_evaluation()