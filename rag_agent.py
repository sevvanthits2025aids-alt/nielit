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
    for item in items:
        meta = item.get("metadata") or {}
        page = meta.get("page")
        label = f"Page {page}" if page is not None else "Document"
        context_parts.append(f"[{meta.get('source', source)} - {label}]\n{item['document']}")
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
            "You are a technical research analyst. Extract exact facts, numbers, "
            "and page references from the document context only. Do not invent information."
        ),
    )

    finalizer = AssistantAgent(
        name="finalizer",
        model_client=model_client,
        system_message=(
            "You are the final answer agent. Synthesize the analyst's findings using ONLY "
            "the provided document context. Cite page numbers when available. "
            'If unavailable, say: "I could not find this information in the uploaded document."'
        ),
    )

    team = RoundRobinGroupChat(
        [analyst, finalizer],
        termination_condition=MaxMessageTermination(3),
    )

    task = (
        f"Document Context:\n{context}\n\n"
        f"User Question:\n{question}\n\n"
        "Answer the question concisely using ONLY the document context."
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
