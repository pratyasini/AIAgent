"""CLI entrypoint for the AIAgent LangChain app.

Run an interactive chat loop with the agent:

    python main.py

Or ask a single question and exit:

    python main.py "What is 21 * 2?"
"""

from __future__ import annotations

import sys

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from src.aiagent.agent import build_agent


def _run_once(agent, question: str, chat_history: list) -> str:
    result = agent.invoke({"input": question, "chat_history": chat_history})
    return result["output"]


def main() -> int:
    load_dotenv()

    try:
        agent = build_agent()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    # Single-shot mode: question passed as CLI args.
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(_run_once(agent, question, []))
        return 0

    # Interactive mode.
    print("AIAgent ready. Type 'exit' or 'quit' to leave.\n")
    chat_history: list = []
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        answer = _run_once(agent, question, chat_history)
        print(f"agent> {answer}\n")
        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
