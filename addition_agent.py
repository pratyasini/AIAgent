"""A simple LangChain agent that adds any number of numbers.

The agent is backed by an OpenAI-compatible LLM gateway and uses a single
`add` tool to perform the arithmetic, so the model decides when and how to
call the tool rather than computing the sum itself.

Usage:
    python addition_agent.py "add 2, 3 and 10"
    python addition_agent.py            # interactive prompt
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# Gateway defaults (can be overridden via environment variables / .env).
DEFAULT_BASE_URL = "https://llmgwext-wp.tekstac.com"
DEFAULT_MODEL = "global.anthropic.claude-haiku-4-5-20251001-v1:0"


@tool
def add(numbers: list[float]) -> float:
    """Add together all of the numbers in the list and return the total."""
    return float(sum(numbers))


def build_agent() -> AgentExecutor:
    """Create the tool-calling addition agent."""
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set OPENAI_API_KEY (or LLM_API_KEY) to your gateway API key. "
            "See .env.example."
        )

    base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL)
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)

    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant that adds numbers. "
                "Always use the `add` tool to compute sums; never add in "
                "your head. Reply with the final total.",
            ),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ]
    )

    agent = create_tool_calling_agent(llm, [add], prompt)
    return AgentExecutor(agent=agent, tools=[add], verbose=True)


def main() -> None:
    agent = build_agent()

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("Enter numbers to add: ")

    result = agent.invoke({"input": query})
    print("\nResult:", result["output"])


if __name__ == "__main__":
    main()
