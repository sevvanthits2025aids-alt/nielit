import asyncio
import chromadb

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_ext.models.ollama import OllamaChatCompletionClient


async def main():

    # =========================
    # 1. Connect to ChromaDB
    # =========================

    client = chromadb.PersistentClient(path="./chroma_db")

    collection = client.get_collection(
        name="industrial_documents"
    )

    # =========================
    # 2. Connect to local Qwen
    # =========================

    model_client = OllamaChatCompletionClient(
        model="qwen2.5:3b"
    )

    # =========================
    # 3. Create Agents
    # =========================

    planner = AssistantAgent(
        name="planner",
        model_client=model_client,
        system_message="""
You are a planning agent.

Understand the user's question and create a simple plan
for answering it using the provided document context.

Do not give the final answer.
"""
    )

    researcher = AssistantAgent(
        name="researcher",
        model_client=model_client,
        system_message="""
You are a research agent.

Use the document context and the planner's instructions.
Find the exact information needed to answer the question.

Do not invent information.
"""
    )

    finalizer = AssistantAgent(
        name="finalizer",
        model_client=model_client,
        system_message="""
You are the final answer agent.

Use the planner's and researcher's information.
Answer the user's question clearly and simply.

Use ONLY the provided document context.
If the information is not available, say:
"I could not find this information in the maintenance document."
"""
    )

    # =========================
    # 4. Create Team
    # =========================

    team = RoundRobinGroupChat(
        [planner, researcher, finalizer],
        termination_condition=MaxMessageTermination(4)
    )

    # =========================
    # 5. Get User Question
    # =========================

    question = input(
        "Ask about the maintenance document: "
    )

    # =========================
    # 6. Retrieve Context from RAG
    # =========================

    results = collection.query(
        query_texts=[question],
        n_results=1
    )

    context = results["documents"][0][0]

    # =========================
    # 7. Give RAG Context to Agents
    # =========================

    task = f"""
Document Context:

{context}

User Question:

{question}

Answer the question using ONLY the document context.
"""

    # =========================
    # 8. Run Multi-Agent Team
    # =========================

    result = await team.run(
        task=task
    )

    # =========================
    # 9. Display Results
    # =========================

    for message in result.messages:
        print(f"\n{message.source}:")
        print(message.content)


asyncio.run(main())