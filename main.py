"""Command-line entrypoint for the LangChain agent.

Usage:
    python main.py "What is 12 * (3 + 4)?"
    python main.py            # starts an interactive REPL
"""

from __future__ import annotations

import sys

from agent import build_agent


def _repl() -> None:
    print("LangChain agent ready. Type 'exit' or 'quit' to leave.\n")
    executor = build_agent(verbose=False)
    while True:
        try:
            query = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue
        answer = executor.invoke({"input": query})["output"]
        print(f"agent> {answer}\n")


def main() -> None:
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        executor = build_agent(verbose=True)
        answer = executor.invoke({"input": query})["output"]
        print(f"\n{answer}")
    else:
        _repl()


if __name__ == "__main__":
    main()
