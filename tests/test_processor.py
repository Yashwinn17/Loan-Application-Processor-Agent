"""Tests for the Loan Application Processor.

Run: python -m pytest tests/ -v -m "not integration"
"""

import pytest
from datetime import datetime

from src.models import (
    Applicant, LoanRequest, LoanApplication,
    DocumentCheck, DocumentVerificationResult,
    CreditReport, CreditAnalysisResult,
    RiskScore, LoanDecision, HumanReview,
    GraphState,
)
from src.tools import (
    verify_documents, pull_credit_report, calculate_risk_score,
    run_document_verification, run_credit_check,
)


# ─── Model Tests ─────────────────────────────────────────────────────

class TestModels:
    def test_applicant_creation(self):
        a = Applicant(
            name="Jane Doe", ssn_last4="1234",
            annual_income=90000, employment_status="employed",
        )
        assert a.name == "Jane Doe"
        assert a.annual_income == 90000

    def test_loan_request_validation(self):
        lr = LoanRequest(amount=250000, purpose="home_purchase", term_months=360)
        assert lr.amount == 250000
        assert lr.term_months == 360

    def test_loan_request_invalid_amount(self):
        with pytest.raises(Exception):
            LoanRequest(amount=-1000, purpose="personal", term_months=60)

    def test_credit_report_score_bounds(self):
        cr = CreditReport(
            credit_score=750, total_debt=50000,
            monthly_debt_payments=1500, credit_utilization_pct=25,
            delinquencies_last_2y=0, bankruptcies=0,
            open_accounts=8, credit_history_years=12,
        )
        assert 300 <= cr.credit_score <= 850

    def test_credit_score_out_of_range(self):
        with pytest.raises(Exception):
            CreditReport(
                credit_score=900, total_debt=0,
                monthly_debt_payments=0, credit_utilization_pct=0,
                delinquencies_last_2y=0, bankruptcies=0,
                open_accounts=1, credit_history_years=1,
            )

    def test_risk_score_bounds(self):
        rs = RiskScore(
            overall_score=45, credit_risk=30, income_risk=50,
            collateral_risk=40, fraud_risk=10, risk_tier="moderate",
            recommended_rate=7.5, max_approved_amount=200000,
        )
        assert 0 <= rs.overall_score <= 100

    def test_graph_state_serializable(self):
        """GraphState must be fully JSON-serializable for checkpointing."""
        state = GraphState(
            application=LoanApplication(
                application_id="TEST-001",
                applicant=Applicant(name="Test", ssn_last4="0000", annual_income=50000),
                loan=LoanRequest(amount=100000, purpose="personal", term_months=60),
            ),
            current_stage="intake",
        )
        # Must not raise
        data = state.model_dump()
        restored = GraphState(**data)
        assert restored.application.application_id == "TEST-001"

    def test_graph_state_full_pipeline(self):
        """Test that state can hold data from all pipeline stages."""
        state = GraphState(
            current_stage="complete",
            doc_verification=DocumentVerificationResult(all_verified=True),
            credit_analysis=CreditAnalysisResult(
                credit_report=CreditReport(
                    credit_score=720, total_debt=30000,
                    monthly_debt_payments=800, credit_utilization_pct=20,
                    delinquencies_last_2y=0, bankruptcies=0,
                    open_accounts=5, credit_history_years=8,
                ),
                debt_to_income_ratio=25.0, credit_tier="good",
            ),
            risk_score=RiskScore(
                overall_score=30, credit_risk=20, income_risk=25,
                collateral_risk=35, fraud_risk=8, risk_tier="moderate",
                recommended_rate=6.5, max_approved_amount=100000,
            ),
            human_review=HumanReview(
                reviewer_name="Test", action="approve", comments="LGTM",
            ),
            decision=LoanDecision(
                decision="approved", approved_amount=100000,
                approved_rate=6.5, approved_term_months=60,
            ),
            processing_log=["entry1", "entry2"],
        )
        data = state.model_dump()
        assert data["current_stage"] == "complete"


# ─── Tool Tests ──────────────────────────────────────────────────────

class TestTools:
    def test_document_verification(self):
        result = verify_documents.invoke({
            "application_id": "TEST-001",
            "loan_purpose": "personal",
        })
        assert "checks" in result
        assert len(result["checks"]) > 0

    def test_doc_verification_deterministic(self):
        r1 = verify_documents.invoke({"application_id": "TEST-001", "loan_purpose": "personal"})
        r2 = verify_documents.invoke({"application_id": "TEST-001", "loan_purpose": "personal"})
        assert r1 == r2

    def test_doc_verification_varies_by_purpose(self):
        personal = verify_documents.invoke({"application_id": "TEST-001", "loan_purpose": "personal"})
        home = verify_documents.invoke({"application_id": "TEST-001", "loan_purpose": "home_purchase"})
        # Home purchase requires more docs
        assert len(home["checks"]) > len(personal["checks"])

    def test_credit_report(self):
        result = pull_credit_report.invoke({
            "application_id": "TEST-001",
            "annual_income": 85000,
        })
        assert "credit_report" in result
        assert 300 <= result["credit_report"]["credit_score"] <= 850

    def test_credit_report_deterministic(self):
        r1 = pull_credit_report.invoke({"application_id": "TEST-002", "annual_income": 100000})
        r2 = pull_credit_report.invoke({"application_id": "TEST-002", "annual_income": 100000})
        assert r1 == r2

    def test_risk_scoring(self):
        result = calculate_risk_score.invoke({
            "application_id": "TEST-001",
            "credit_score": 720,
            "dti_ratio": 28.0,
            "loan_amount": 250000,
            "annual_income": 85000,
            "loan_purpose": "home_purchase",
            "property_value": 320000,
            "delinquencies": 0,
            "bankruptcies": 0,
        })
        assert 0 <= result["overall_score"] <= 100
        assert result["risk_tier"] in ["low", "moderate", "elevated", "high", "critical"]

    def test_risk_higher_for_bad_credit(self):
        good = calculate_risk_score.invoke({
            "application_id": "GOOD-001", "credit_score": 780, "dti_ratio": 20,
            "loan_amount": 100000, "annual_income": 100000, "loan_purpose": "personal",
            "property_value": 0, "delinquencies": 0, "bankruptcies": 0,
        })
        bad = calculate_risk_score.invoke({
            "application_id": "BAD-001", "credit_score": 520, "dti_ratio": 55,
            "loan_amount": 100000, "annual_income": 60000, "loan_purpose": "personal",
            "property_value": 0, "delinquencies": 4, "bankruptcies": 1,
        })
        assert bad["overall_score"] > good["overall_score"]

    def test_wrapper_functions(self):
        doc = run_document_verification("TEST-001", "personal")
        assert isinstance(doc, DocumentVerificationResult)
        credit = run_credit_check("TEST-001", 85000)
        assert isinstance(credit, CreditAnalysisResult)


# ─── Integration Tests ───────────────────────────────────────────────

class TestIntegration:
    @pytest.mark.integration
    def test_graph_builds(self):
        from src.agent import build_graph
        from langgraph.checkpoint.memory import MemorySaver
        graph = build_graph(checkpointer=MemorySaver())
        assert graph is not None

    @pytest.mark.integration
    def test_full_pipeline(self):
        from src.agent import start_application, resume_with_review
        from langgraph.checkpoint.memory import MemorySaver

        app = LoanApplication(
            application_id="INT-TEST-001",
            applicant=Applicant(name="Test User", ssn_last4="9999", annual_income=90000),
            loan=LoanRequest(amount=200000, purpose="home_purchase", term_months=360, property_value=280000),
        )

        # Start — should pause at human review
        result = start_application(app, thread_id="test_thread_001")
        assert result.get("is_paused") or result.get("current_stage") == "human_review"

        # Resume with approval
        review = HumanReview(
            reviewer_name="Test Reviewer", action="approve",
            comments="Approved for testing",
            reviewed_at=datetime.now().isoformat(),
        )
        final = resume_with_review("test_thread_001", review)
        assert final.get("current_stage") == "complete"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-m", "not integration"])
