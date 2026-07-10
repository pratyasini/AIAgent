"""A LangChain-powered Loan Eligibility Assistant.

The assistant can answer questions about loan products, check an applicant's
eligibility against bank policies, explain why a decision was made, and suggest
next steps.  It is implemented as a tool-calling agent backed by an
OpenAI-compatible LLM gateway.

Usage:
    python loan_eligibility_agent.py "What loan products do you offer?"
    python loan_eligibility_agent.py "I am 30, earn $60k, full-time, credit 720. Can I get a $10k personal loan?"
    python loan_eligibility_agent.py            # interactive prompt
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# Gateway defaults (can be overridden via environment variables / .env).
DEFAULT_BASE_URL = "https://llmgwext-wp.tekstac.com"
DEFAULT_MODEL = "global.anthropic.claude-haiku-4-5-20251001-v1:0"

LOAN_PRODUCTS: dict[str, dict[str, Any]] = {
    "personal": {
        "label": "Personal Loan",
        "min_age": 21,
        "max_age": 65,
        "min_credit_score": 650,
        "max_dti": 0.40,
        "min_annual_income": 30000,
        "min_employment_months": 12,
        "interest_rate": 0.10,
        "max_term_months": 60,
        "max_loan_to_income": 5,
    },
    "auto": {
        "label": "Auto Loan",
        "min_age": 18,
        "max_age": 70,
        "min_credit_score": 620,
        "max_dti": 0.45,
        "min_annual_income": 25000,
        "min_employment_months": 6,
        "interest_rate": 0.05,
        "max_term_months": 84,
        "max_loan_to_income": 3,
    },
    "home": {
        "label": "Home Loan",
        "min_age": 21,
        "max_age": 65,
        "min_credit_score": 700,
        "max_dti": 0.43,
        "min_annual_income": 50000,
        "min_employment_months": 24,
        "interest_rate": 0.04,
        "max_term_months": 360,
        "max_loan_to_income": 8,
    },
    "education": {
        "label": "Education Loan",
        "min_age": 18,
        "max_age": 35,
        "min_credit_score": 600,
        "max_dti": 0.35,
        "min_annual_income": 0,
        "min_employment_months": 0,
        "interest_rate": 0.06,
        "max_term_months": 120,
        "max_loan_to_income": 10,
    },
}


class LoanApplication(BaseModel):
    """Applicant information used by the eligibility check."""

    age: int | None = Field(None, description="Applicant age in years.")
    annual_income: float | None = Field(None, description="Total annual income in USD.")
    employment_status: str | None = Field(
        None,
        description="Employment status, e.g., full-time, part-time, self-employed, unemployed.",
    )
    credit_score: int | None = Field(None, description="FICO-style credit score.")
    loan_amount: float | None = Field(None, description="Requested loan amount in USD.")
    loan_purpose: str | None = Field(
        None,
        description="Purpose of the loan, e.g., personal, auto, home, education.",
    )
    existing_monthly_debt: float | None = Field(
        None,
        description="Total existing monthly debt payments (excluding housing) in USD.",
    )
    monthly_housing_cost: float | None = Field(
        None,
        description="Monthly rent or mortgage payment in USD.",
    )
    requested_term_months: int | None = Field(
        None,
        description="Desired loan term in months.",
    )
    months_at_employer: int | None = Field(
        None,
        description="Number of months at the current employer.",
    )


def get_product(purpose: str | None) -> dict[str, Any] | None:
    """Return the product policy for a given purpose, or None if unknown."""
    if not purpose:
        return None
    normalized = purpose.lower().strip().replace(" loan", "").replace("-", " ")
    # Map common synonyms to the product keys.
    synonyms = {
        "personal": ["personal"],
        "auto": ["auto", "car", "vehicle"],
        "home": ["home", "house", "mortgage"],
        "education": ["education", "student", "school", "university"],
    }
    for key, aliases in synonyms.items():
        if any(alias in normalized for alias in aliases):
            return LOAN_PRODUCTS[key]
    return LOAN_PRODUCTS.get(normalized)


def normalize_employment(status: str | None) -> str:
    """Normalize a free-text employment status to a canonical value."""
    if not status:
        return "unknown"
    lowered = status.lower().strip()
    if any(word in lowered for word in ("full", "full-time", "fulltime", "salaried")):
        return "full_time"
    if any(word in lowered for word in ("part", "part-time", "parttime")):
        return "part_time"
    if any(word in lowered for word in ("self", "contract", "freelance", "business")):
        return "self_employed"
    if any(word in lowered for word in ("unemploy", "jobless", "no work")):
        return "unemployed"
    if any(word in lowered for word in ("student", "intern")):
        return "student"
    return "other"


def calculate_monthly_payment(principal: float, annual_rate: float, months: int) -> float:
    """Compute the fixed monthly payment for an amortizing loan.

    Uses the standard amortization formula:
        P = (r * PV) / (1 - (1 + r) ** -n)
    where r is the monthly interest rate and n is the number of payments.
    """
    if months <= 0:
        return 0.0
    if annual_rate <= 0:
        return principal / months
    monthly_rate = annual_rate / 12
    factor = (1 + monthly_rate) ** months
    return principal * (monthly_rate * factor) / (factor - 1)


def evaluate_eligibility(application: LoanApplication) -> dict[str, Any]:
    """Evaluate a loan application against the bank's policies.

    Returns a dictionary with status, explanation, next steps, and supporting
    details such as the estimated monthly payment and debt-to-income ratio.
    """
    required_fields = [
        "age",
        "annual_income",
        "employment_status",
        "credit_score",
        "loan_amount",
        "loan_purpose",
    ]
    missing = [
        field for field in required_fields if getattr(application, field) is None
    ]
    if missing:
        return {
            "status": "INCOMPLETE",
            "missing_fields": missing,
            "explanation": (
                "I need more information to check eligibility. Missing fields: "
                f"{', '.join(missing)}."
            ),
            "next_steps": (
                "Please provide the missing details so I can evaluate your application."
            ),
        }

    product = get_product(application.loan_purpose)
    if product is None:
        products = ", ".join(LOAN_PRODUCTS.keys())
        return {
            "status": "INCOMPLETE",
            "missing_fields": ["loan_purpose"],
            "explanation": (
                f"'{application.loan_purpose}' is not a recognized loan purpose. "
                f"Choose one of: {products}."
            ),
            "next_steps": "Please specify a valid loan purpose.",
        }

    monthly_income = application.annual_income / 12.0
    existing_debt = application.existing_monthly_debt or 0.0
    housing_cost = application.monthly_housing_cost or 0.0

    term = application.requested_term_months
    if term is None or term <= 0:
        term = product["max_term_months"]
    elif term > product["max_term_months"]:
        term = product["max_term_months"]

    payment = calculate_monthly_payment(application.loan_amount, product["interest_rate"], term)
    total_monthly_debt = existing_debt + housing_cost + payment
    dti = total_monthly_debt / monthly_income if monthly_income else 1.0

    reasons: list[str] = []

    if application.age < product["min_age"] or application.age > product["max_age"]:
        reasons.append(
            f"Age {application.age} is outside the accepted range "
            f"({product['min_age']}-{product['max_age']})."
        )
    if application.credit_score < product["min_credit_score"]:
        reasons.append(
            f"Credit score {application.credit_score} is below the minimum "
            f"{product['min_credit_score']} for the {product['label']}."
        )
    if application.annual_income < product["min_annual_income"]:
        reasons.append(
            f"Annual income ${application.annual_income:,.2f} is below the minimum "
            f"${product['min_annual_income']:,.2f} for the {product['label']}."
        )
    if dti > product["max_dti"]:
        reasons.append(
            f"Debt-to-income ratio is {dti:.2%}, which exceeds the maximum "
            f"{product['max_dti']:.2%} for the {product['label']}. "
            f"Estimated new monthly payment is ${payment:,.2f}."
        )
    max_loan = application.annual_income * product["max_loan_to_income"]
    if application.loan_amount > max_loan:
        reasons.append(
            f"Requested loan amount ${application.loan_amount:,.2f} exceeds the "
            f"maximum allowed ({product['max_loan_to_income']}x annual income, "
            f"${max_loan:,.2f}) for the {product['label']}."
        )
    employment = normalize_employment(application.employment_status)
    if employment == "unemployed":
        reasons.append(
            f"Employment status '{application.employment_status}' does not meet the "
            f"requirements for the {product['label']}."
        )
    if (
        application.months_at_employer is not None
        and application.months_at_employer < product["min_employment_months"]
    ):
        reasons.append(
            f"Only {application.months_at_employer} months at the current employer; "
            f"minimum {product['min_employment_months']} required."
        )

    if reasons:
        status = "REJECTED"
        explanation = (
            "The application does not meet one or more bank policies: "
            + " ".join(reasons)
        )
        next_steps = (
            "Review the reasons above. You may improve your credit score, pay down "
            "existing debt, request a smaller amount, choose a shorter term, or "
            "provide a co-signer. Speak with a loan officer if you have questions."
        )
    else:
        status = "APPROVED"
        explanation = (
            f"The application meets all criteria for the {product['label']}. "
            f"Estimated monthly payment is ${payment:,.2f} over {term} months "
            f"at {product['interest_rate']:.2%} interest."
        )
        next_steps = (
            "Prepare proof of income, identity, and address. A loan officer will "
            "contact you within 1-2 business days to finalize the application. "
            "You may also upload documents through the portal."
        )

    return {
        "status": status,
        "product": product["label"],
        "requested_amount": application.loan_amount,
        "estimated_monthly_payment": round(payment, 2),
        "term_months": term,
        "interest_rate": product["interest_rate"],
        "debt_to_income_ratio": round(dti, 4),
        "reasons": reasons,
        "explanation": explanation,
        "next_steps": next_steps,
    }


@tool
def get_loan_products() -> str:
    """Return a summary of the loan products offered by the bank."""
    lines = ["We offer the following loan products:"]
    for key, product in LOAN_PRODUCTS.items():
        lines.append(
            f"\n{product['label']} ({key})\n"
            f"  - Interest rate: {product['interest_rate']:.2%}\n"
            f"  - Term: up to {product['max_term_months']} months\n"
            f"  - Minimum credit score: {product['min_credit_score']}\n"
            f"  - Minimum annual income: ${product['min_annual_income']:,.2f}\n"
            f"  - Maximum debt-to-income ratio: {product['max_dti']:.2%}\n"
            f"  - Maximum loan: {product['max_loan_to_income']}x annual income"
        )
    return "\n".join(lines)


@tool(args_schema=LoanApplication)
def check_eligibility(**kwargs: Any) -> str:
    """Check whether a loan application is eligible based on the bank's policies.

    The model should extract applicant details from the conversation and pass them
    as keyword arguments.  Missing required fields will return an INCOMPLETE status
    and ask the user for the missing information.
    """
    application = LoanApplication(**kwargs)
    result = evaluate_eligibility(application)
    return json.dumps(result, indent=2)


SYSTEM_PROMPT = (
    "You are an intelligent Loan Eligibility Assistant for a bank. Your goals:\n"
    "1. Answer questions about loan products.\n"
    "2. Check basic loan eligibility using the bank's policies.\n"
    "3. Explain why a loan is approved or rejected.\n"
    "4. Provide clear next steps for the applicant.\n\n"
    "Use the `get_loan_products` tool when the user asks about products, rates, "
    "terms, or general loan information.\n\n"
    "Use the `check_eligibility` tool when the user asks about eligibility, "
    "approval, rejection, or wants an explanation of a decision. "
    "Extract the applicant details (age, annual income, employment status, "
    "credit score, loan amount, loan purpose, existing debt, housing cost, "
    "term, months at employer) from the user's message. If required details are "
    "missing, ask the user for them before calling the tool.\n\n"
    "After calling `check_eligibility`, interpret the JSON result. Provide a "
    "clear, concise response that includes: the decision (APPROVED, REJECTED, or "
    "INCOMPLETE), a plain-language explanation of the decision, and the next steps. "
    "Do not simply return raw JSON. Be polite and professional."
)


def build_agent() -> AgentExecutor:
    """Create the tool-calling loan eligibility agent."""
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

    tools = [get_loan_products, check_eligibility]

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ]
    )

    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)


def main() -> None:
    agent = build_agent()

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("How can I help you with your loan today? ")

    result = agent.invoke({"input": query})
    print("\nResult:", result["output"])


if __name__ == "__main__":
    main()
