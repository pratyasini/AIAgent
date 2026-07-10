from __future__ import annotations

import json
import os

from loan_eligibility_agent import (
    LOAN_PRODUCTS,
    LoanApplication,
    build_agent,
    calculate_monthly_payment,
    check_eligibility,
    evaluate_eligibility,
    get_loan_products,
)


class TestLoanProducts:
    def test_get_loan_products_includes_all_products(self) -> None:
        result = get_loan_products.invoke({})
        for product in LOAN_PRODUCTS.values():
            assert product["label"] in result


class TestMonthlyPayment:
    def test_zero_interest(self) -> None:
        assert calculate_monthly_payment(12_000, 0, 12) == 1_000

    def test_positive_interest(self) -> None:
        payment = calculate_monthly_payment(10_000, 0.10, 36)
        assert payment > 0
        assert round(payment, 2) == 322.67


class TestEligibilityEngine:
    def test_approved_application(self) -> None:
        app = LoanApplication(
            age=30,
            annual_income=60_000,
            employment_status="full-time",
            credit_score=720,
            loan_amount=10_000,
            loan_purpose="personal",
            existing_monthly_debt=100,
            monthly_housing_cost=1_000,
            requested_term_months=36,
        )
        result = evaluate_eligibility(app)
        assert result["status"] == "APPROVED"
        assert result["product"] == "Personal Loan"
        assert result["estimated_monthly_payment"] > 0
        assert not result["reasons"]

    def test_rejected_low_credit(self) -> None:
        app = LoanApplication(
            age=30,
            annual_income=60_000,
            employment_status="full-time",
            credit_score=600,
            loan_amount=10_000,
            loan_purpose="personal",
        )
        result = evaluate_eligibility(app)
        assert result["status"] == "REJECTED"
        assert "credit score" in result["explanation"].lower()

    def test_rejected_high_dti(self) -> None:
        app = LoanApplication(
            age=35,
            annual_income=60_000,
            employment_status="full-time",
            credit_score=720,
            loan_amount=50_000,
            loan_purpose="personal",
            existing_monthly_debt=1_500,
            monthly_housing_cost=1_500,
            requested_term_months=60,
        )
        result = evaluate_eligibility(app)
        assert result["status"] == "REJECTED"
        assert "debt-to-income" in result["explanation"].lower()

    def test_incomplete_missing_fields(self) -> None:
        app = LoanApplication(
            age=30,
            annual_income=60_000,
        )
        result = evaluate_eligibility(app)
        assert result["status"] == "INCOMPLETE"
        assert result["missing_fields"]

    def test_unknown_loan_purpose(self) -> None:
        app = LoanApplication(
            age=30,
            annual_income=60_000,
            employment_status="full-time",
            credit_score=720,
            loan_amount=10_000,
            loan_purpose="vacation",
        )
        result = evaluate_eligibility(app)
        assert result["status"] == "INCOMPLETE"
        assert "loan_purpose" in result["missing_fields"]


class TestCheckEligibilityTool:
    def test_tool_returns_json_string(self) -> None:
        response = check_eligibility.invoke(
            {
                "age": 30,
                "annual_income": 60_000,
                "employment_status": "full-time",
                "credit_score": 720,
                "loan_amount": 10_000,
                "loan_purpose": "personal",
                "existing_monthly_debt": 100,
                "monthly_housing_cost": 1_000,
                "requested_term_months": 36,
            }
        )
        parsed = json.loads(response)
        assert parsed["status"] == "APPROVED"

    def test_tool_incomplete_response(self) -> None:
        response = check_eligibility.invoke({"age": 30})
        parsed = json.loads(response)
        assert parsed["status"] == "INCOMPLETE"


class TestBuildAgent:
    def test_build_agent_returns_executor(self) -> None:
        os.environ.setdefault("OPENAI_API_KEY", "test-key")
        executor = build_agent()
        assert executor is not None
        tool_names = {tool.name for tool in executor.tools}
        assert tool_names == {"get_loan_products", "check_eligibility"}
