# AIAgent

A simple [LangChain](https://python.langchain.com/) tool-calling agent that adds
any number of numbers. The LLM decides when to call an `add` tool, which performs
the actual arithmetic.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # then edit .env with your gateway credentials
```

The agent talks to an OpenAI-compatible LLM gateway. Configure it via
environment variables (or a `.env` file):

| Variable          | Description                          | Default                                               |
| ----------------- | ------------------------------------ | ----------------------------------------------------- |
| `OPENAI_API_KEY`  | Gateway API key (required)           | —                                                     |
| `OPENAI_BASE_URL` | Gateway base URL                     | `https://llmgwext-wp.tekstac.com`                     |
| `LLM_MODEL`       | Model id enabled on the gateway      | `global.anthropic.claude-haiku-4-5-20251001-v1:0`     |

Other enabled models: `global.anthropic.claude-opus-4-5-20251101-v1:0`,
`global.anthropic.claude-sonnet-4-6`.

## Usage

```bash
# one-shot
python addition_agent.py "add 2, 3, 10 and 100"

# interactive
python addition_agent.py
```

Example output:

```
Invoking: `add` with `{'numbers': [2, 3, 10, 100]}`
Result: The total is 115.
```
