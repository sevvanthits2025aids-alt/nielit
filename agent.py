import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_ext.models.ollama import OllamaChatCompletionClient


async def main():

    # Local Qwen model
    model_client = OllamaChatCompletionClient(
        model="qwen2.5:3b"
    )

    # Agent 1: Planner
    planner = AssistantAgent(
        name="planner",
        model_client=model_client,
        system_message="""
You are a planning agent.

Your job:
1. Understand the user's question.
2. Break the task into simple steps.
3. Give a clear plan to the next agent.
4. Do not write the final answer.
"""
    )

    # Agent 2: Researcher
    researcher = AssistantAgent(
        name="researcher",
        model_client=model_client,
        system_message="""
You are a research agent.

Your job:
1. Read the planner's instructions.
2. Analyze the topic.
3. Provide useful technical information.
4. Prepare the information for the finalizer.
"""
    )

    # Agent 3: Finalizer
    finalizer = AssistantAgent(
        name="finalizer",
        model_client=model_client,
        system_message="""
You are the final answer agent.

Your job:
1. Read the planner and researcher messages.
2. Combine the useful information.
3. Remove unnecessary details.
4. Give a clear, simple and well-structured final answer.
"""
    )

    # Three-agent team
    team = RoundRobinGroupChat(
        [planner, researcher, finalizer],
        termination_condition=MaxMessageTermination(4)
    )

    # Get question from user
    question = input("Enter your question: ")

    # Run the agents
    result = await team.run(
        task=question
    )

    # Display conversation
    for message in result.messages:
        print(f"\n{message.source}:")
        print(message.content)


asyncio.run(main())