import asyncio
import json
import os
import time
import chromadb

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.ollama import OllamaChatCompletionClient

from retrieval_engine import HybridRetriever

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
ACTIVE_DOCUMENT_FILE = os.path.join(BASE_DIR, "active_document.json")


def resolve_default_source(collection) -> str:
    if os.path.exists(ACTIVE_DOCUMENT_FILE):
        try:
            with open(ACTIVE_DOCUMENT_FILE, "r", encoding="utf-8") as handle:
                filename = json.load(handle).get("filename")
                if filename:
                    return filename
        except (OSError, json.JSONDecodeError):
            pass
    sample = collection.peek(limit=1)
    metas = sample.get("metadatas") or []
    if metas and metas[0].get("source"):
        return metas[0]["source"]
    return "maintenance_guide"


async def main():
    total_start = time.perf_counter()

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name="industrial_documents")
    retriever = HybridRetriever(collection)

    source = resolve_default_source(collection)
    question = input(f"Ask about [{source}]: ").strip()
    if not question:
        print("No question provided.")
        return

    items, timings = retriever.retrieve(
        query=question,
        source=source,
        top_k=4,
        candidate_k=12,
        max_context_chars=4200,
    )
    if not items:
        print(f"No indexed content found for source '{source}'.")
        return

    context_parts = []
    for evidence_number, item in enumerate(items, start=1):
        meta = item.get("metadata") or {}
        page = meta.get("page")
        page_label = str(page) if page is not None else "not provided"
        context_parts.append(
            f"[EVIDENCE {evidence_number} | SOURCE: {meta.get('source', source)} "
            f"| PHYSICAL PDF PAGE: {page_label}]\n{item['document']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    model_client = OllamaChatCompletionClient(
        model="qwen2.5:3b",
        options={
            "temperature": 0.1,
            "num_predict": 280,
            "num_ctx": 2048,
            "repeat_penalty": 1.1,
            "repeat_last_n": 64,
        },
    )

    analyst = AssistantAgent(
        name="technical_analyst",
        model_client=model_client,
        system_message=(
            "Extract only facts directly supported by the supplied industrial document evidence. "
            "Preserve exact values, signs, units, equipment identifiers, and dates. Distinguish "
            "qualification criteria from proposed-plant specifications. Note missing facts and "
            "conflicting values with their page labels. Do not infer or invent information."
        ),
    )

    finalizer = AssistantAgent(
        name="finalizer",
        model_client=model_client,
        system_message=(
            "Answer the exact question concisely using only analyst findings supported by the "
            "provided document context. Preserve exact values and units, cite available page labels, "
            "and distinguish explicit facts from inferences. State conflicts instead of silently "
            "selecting a value. If requested evidence is missing, say it is not available in the "
            "retrieved document context. Never invent details."
        ),
    )

    team = RoundRobinGroupChat(
        [analyst, finalizer],
        termination_condition=MaxMessageTermination(3),
    )

    task = (
        f"RETRIEVED DOCUMENT EVIDENCE:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "Answer each requested part using only directly supported evidence. Keep exact values and "
        "units, cite page labels, and identify any conflict or missing information."
    )

    agent_start = time.perf_counter()
    try:
        result = await team.run(task=task)
    finally:
        await model_client.close()
    agent_time = time.perf_counter() - agent_start
    total_time = time.perf_counter() - total_start

    for message in result.messages:
        print(f"\n{message.source}:")
        print(message.content)

    print(
        f"\n[Timings] retrieval={timings['chromadb_retrieval']:.3f}s "
        f"(emb={timings['embedding_generation']:.3f}s, vec={timings['vector_retrieval']:.3f}s, "
        f"bm25={timings['bm25_retrieval']:.3f}s) | autogen={agent_time:.3f}s | total={total_time:.3f}s"
    )


if __name__ == "__main__":
    asyncio.run(main())
