# AIAgent

A minimal, tool-calling AI agent built with [LangChain](https://python.langchain.com/).

The agent uses an OpenAI chat model and can call small local tools (a safe
calculator and a clock) when they help it answer a question.

## Project layout

```
agent/
  __init__.py   # package exports
  tools.py      # @tool functions exposed to the agent
  agent.py      # builds the tool-calling AgentExecutor
main.py         # CLI entrypoint (one-shot query or interactive REPL)
requirements.txt
.env.example    # copy to .env and add your OPENAI_API_KEY
```

## Getting Started

1. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Configure credentials:

   ```bash
   cp .env.example .env
   # edit .env and set OPENAI_API_KEY (and optionally OPENAI_MODEL)
   ```

3. Run the agent:

   ```bash
   # one-shot question
   python main.py "What is 12 * (3 + 4)?"

   # interactive REPL
   python main.py
   ```

## Using the agent from Python

```python
from agent import run_agent

print(run_agent("What time is it, and what is 2 ** 10?"))
```

## Adding tools

Add a new `@tool`-decorated function in `agent/tools.py` and include it in
`get_tools()`. The function's docstring tells the model when and how to use it,
so keep it clear and specific.

## License

TBD
