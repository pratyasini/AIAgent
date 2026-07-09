# AIAgent

A simple [LangChain](https://python.langchain.com/) agent app in Python. It wires
an OpenAI chat model to a small set of tools and exposes a command-line chat loop.

## Features

- Tool-calling agent built with `create_tool_calling_agent` + `AgentExecutor`.
- Example tools: a safe arithmetic `calculator` and `current_datetime`.
- Interactive CLI chat loop with conversation memory, plus a single-shot mode.

## Project structure

```
AIAgent/
├── main.py                 # CLI entrypoint
├── requirements.txt
├── .env.example
└── src/aiagent/
    ├── agent.py            # builds the AgentExecutor
    └── tools.py            # tools exposed to the agent
```

## Getting Started

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure your API key:

   ```bash
   cp .env.example .env
   # edit .env and set OPENAI_API_KEY
   ```

## Usage

Interactive chat:

```bash
python main.py
```

Single question:

```bash
python main.py "What is 21 * 2, and what is the current UTC time?"
```

Type `exit` or `quit` to leave the interactive session.

## Configuration

| Variable         | Description                          | Default       |
| ---------------- | ------------------------------------ | ------------- |
| `OPENAI_API_KEY` | OpenAI API key (required).           | —             |
| `OPENAI_MODEL`   | Chat model to use.                   | `gpt-4o-mini` |

## License

TBD
