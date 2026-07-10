# AIAgent

A collection of [LangChain](https://python.langchain.com/) tool-calling agents.

* `addition_agent.py` — adds any number of numbers using an `add` tool.
* `loan_eligibility_agent.py` — a Loan Eligibility Assistant that answers product
  questions, checks eligibility, explains decisions, and suggests next steps.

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

## Loan Eligibility Assistant

The `loan_eligibility_agent.py` script answers customer questions about loan
products, checks basic eligibility against configurable bank policies, explains
approval/rejection reasons, and suggests next steps.

Install dev dependencies to run tests and linting:

```bash
pip install -r requirements.txt -r requirements-dev.txt
```

Usage:

```bash
# Ask about products
python loan_eligibility_agent.py "What loan products do you offer?"

# Check eligibility
python loan_eligibility_agent.py "I am 30, earn $60k, full-time, credit 720. Can I get a $10k personal loan?"

# Interactive
python loan_eligibility_agent.py
```

Example eligibility check output:

```
...
Invoking: `check_eligibility` with `{'age': 30, ...}`

Result: Your application for the Personal Loan has been APPROVED. Estimated
monthly payment: $322.67 over 36 months at 10.00% interest. Prepare proof of
income, identity, and address. A loan officer will contact you within 1-2
business days.
```

Run the tests:

```bash
python -m pytest tests/ -v
```

Run linting:

```bash
ruff check .
```
