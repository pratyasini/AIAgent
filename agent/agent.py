"""Build and run a tool-calling LangChain agent.

The agent uses an OpenAI chat model together with the tools defined in
``agent.tools``. It follows the standard LangChain pattern:

    prompt -> create_tool_calling_agent -> AgentExecutor

``build_agent`` wires everything together and ``run_agent`` is a thin
convenience wrapper for a single query.
"""

from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from .tools import get_tools

DEFAULT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the available tools when they help you "
    "answer accurately. If a tool is not needed, answer directly and "
    "concisely."
)


def build_agent(
    model: Optional[str] = None,
    temperature: float = 0.0,
    verbose: bool = True,
) -> AgentExecutor:
    """Create an ``AgentExecutor`` backed by an OpenAI chat model.

    Args:
        model: OpenAI model name. Defaults to ``OPENAI_MODEL`` env var or
            ``gpt-4o-mini``.
        temperature: Sampling temperature for the model.
        verbose: When ``True`` the executor logs its reasoning steps.

    Raises:
        RuntimeError: if ``OPENAI_API_KEY`` is not set.
    """
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add "
            "your key, or export it in your shell."
        )

    llm = ChatOpenAI(
        model=model or os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
        temperature=temperature,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ]
    )

    tools = get_tools()
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=verbose)


def run_agent(query: str, **kwargs) -> str:
    """Build an agent, run a single query, and return the text answer."""
    executor = build_agent(**kwargs)
    result = executor.invoke({"input": query})
    return result["output"]
