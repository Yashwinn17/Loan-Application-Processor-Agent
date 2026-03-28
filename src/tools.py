"""Loan processing tools — simulated APIs for document checks, credit bureau, risk scoring.

In production these would hit:
- Document OCR service (Textract, Document AI) for PDF extraction
- Experian/Equifax/TransUnion APIs for credit reports
- Internal risk models and fraud detection systems
- Compliance/regulatory screening databases

For Day 11, we simulate with realistic data so the LangGraph persistence
patterns (checkpointing, resume, human-in-the-loop) are the focus.
"""

from __future__ import annotations
import hashlib
import random
from langchain_core.tools import tool
from src.models import (
    DocumentCheck, DocumentVerificationResult,
    CreditReport, CreditAnalysisResult,
    LoanApplication,
)


def _app_seed(app_id: str) -> random.Random:
    """Deterministic RNG per application for reproducible results."""
    seed = int(hashlib.md5(app_id.encode()).hexdigest()[:8], 16)
    return random.Random(seed)


# ─── Document Verification ───────────────────────────────────────────

REQUIRED_DOCS = {
    "home_purchase": ["pay_stubs_3mo", "tax_returns_2y", "bank_statements_3mo",
                      "employment_verification", "photo_id", "property_appraisal"],
    "refinance": ["pay_stubs_3mo", "tax_returns_2y", "bank_statements_3mo",
                  "current_mortgage_statement", "photo_id", "property_appraisal"],
    "auto": ["pay_stubs_3mo", "tax_returns_1y", "bank_statements_2mo",
             "photo_id", "vehicle_info"],
    "personal": ["pay_stubs_3mo", "tax_returns_1y", "bank_statements_2mo", "photo_id"],
    "business": ["pay_stubs_3mo", "tax_returns_2y", "bank_statements_6mo",
                 "business_license", "photo_id", "business_plan"],
    "education": ["pay_stubs_3mo", "enrollment_verification", "photo_id"],
    "debt_consolidation": ["pay_stubs_3mo", "tax_returns_1y", "bank_statements_3mo",
                           "debt_schedule", "photo_id"],
}


@tool
def verify_documents(application_id: str, loan_purpose: str) -> dict:
    """Verify all required documents for a loan application.

    Args:
        application_id: Unique application identifier
        loan_purpose: Type of loan (home_purchase, auto, personal, etc.)

    Returns:
        Document verification results with status per document
    """
    rng = _app_seed(application_id)
    required = REQUIRED_DOCS.get(loan_purpose, REQUIRED_DOCS["personal"])

    checks = []
    missing = []
    for doc in required:
        roll = rng.random()
        if roll > 0.85:
            status = "missing"
            missing.append(doc)
            detail = f"{doc} was not provided in the application package"
        elif roll > 0.78:
            status = "needs_review"
            detail = f"{doc} submitted but quality is poor or partially illegible"
        elif roll > 0.75:
            status = "invalid"
            detail = f"{doc} appears expired or does not match applicant information"
        else:
            status = "verified"
            detail = f"{doc} verified successfully against applicant records"

        checks.append(DocumentCheck(
            document_type=doc,
            status=status,
            details=detail,
        ))

    all_ok = all(c.status == "verified" for c in checks)
    needs_review = [c.document_type for c in checks if c.status == "needs_review"]

    notes = "All documents verified." if all_ok else (
        f"{len(missing)} missing, {len(needs_review)} need review. "
        f"Application may proceed with conditions."
    )

    result = DocumentVerificationResult(
        checks=checks,
        all_verified=all_ok,
        missing_documents=missing,
        verification_notes=notes,
    )
    return result.model_dump()


# ─── Credit Bureau Lookup ────────────────────────────────────────────

@tool
def pull_credit_report(application_id: str, annual_income: float) -> dict:
    """Pull credit report from the bureau for an applicant.

    Args:
        application_id: Unique application identifier
        annual_income: Applicant's stated annual income

    Returns:
        Credit report data including score, debt, utilization
    """
    rng = _app_seed(application_id + "_credit")

    # Generate realistic credit profile
    score = int(rng.gauss(700, 80))
    score = max(300, min(850, score))

    monthly_income = annual_income / 12
    # Debt levels correlated with credit score
    if score >= 750:
        debt_ratio = rng.uniform(0.05, 0.25)
        util = rng.uniform(5, 25)
        delinq = 0
        bankruptcies = 0
    elif score >= 670:
        debt_ratio = rng.uniform(0.15, 0.40)
        util = rng.uniform(15, 45)
        delinq = rng.randint(0, 1)
        bankruptcies = 0
    elif score >= 580:
        debt_ratio = rng.uniform(0.30, 0.55)
        util = rng.uniform(35, 70)
        delinq = rng.randint(0, 3)
        bankruptcies = rng.choice([0, 0, 0, 1])
    else:
        debt_ratio = rng.uniform(0.45, 0.75)
        util = rng.uniform(60, 95)
        delinq = rng.randint(1, 6)
        bankruptcies = rng.choice([0, 1, 1])

    total_debt = annual_income * debt_ratio
    monthly_debt = total_debt / 24  # Average monthly obligation

    report = CreditReport(
        credit_score=score,
        total_debt=round(total_debt, 2),
        monthly_debt_payments=round(monthly_debt, 2),
        credit_utilization_pct=round(util, 1),
        delinquencies_last_2y=delinq,
        bankruptcies=bankruptcies,
        open_accounts=rng.randint(3, 15),
        credit_history_years=round(rng.uniform(2, 30), 1),
    )

    # Compute DTI
    dti = (monthly_debt / monthly_income * 100) if monthly_income > 0 else 100

    # Credit tier
    if score >= 750:
        tier = "excellent"
    elif score >= 700:
        tier = "good"
    elif score >= 650:
        tier = "fair"
    elif score >= 580:
        tier = "poor"
    else:
        tier = "very_poor"

    flags = []
    if dti > 43:
        flags.append("DTI exceeds 43% qualified mortgage threshold")
    if util > 50:
        flags.append("High credit utilization above 50%")
    if delinq > 0:
        flags.append(f"{delinq} delinquencies in last 2 years")
    if bankruptcies > 0:
        flags.append(f"Bankruptcy on record ({bankruptcies})")
    if report.credit_history_years < 5:
        flags.append("Limited credit history (under 5 years)")

    analysis = CreditAnalysisResult(
        credit_report=report,
        debt_to_income_ratio=round(dti, 1),
        credit_tier=tier,
        credit_flags=flags,
        credit_summary=f"Score: {score} ({tier}), DTI: {dti:.1f}%, "
                       f"Utilization: {util:.0f}%, Delinquencies: {delinq}",
    )
    return analysis.model_dump()


# ─── Risk Calculation ────────────────────────────────────────────────

@tool
def calculate_risk_score(
    application_id: str,
    credit_score: int,
    dti_ratio: float,
    loan_amount: float,
    annual_income: float,
    loan_purpose: str,
    property_value: float,
    delinquencies: int,
    bankruptcies: int,
) -> dict:
    """Calculate comprehensive risk score for a loan application.

    Args:
        application_id: Unique application identifier
        credit_score: Applicant's credit score (300-850)
        dti_ratio: Debt-to-income ratio percentage
        loan_amount: Requested loan amount
        annual_income: Annual income
        loan_purpose: Loan purpose category
        property_value: Collateral value (0 if unsecured)
        delinquencies: Number of delinquencies last 2 years
        bankruptcies: Number of bankruptcies on record

    Returns:
        Risk score breakdown with tier and recommendations
    """
    rng = _app_seed(application_id + "_risk")

    # Credit risk (0-100, higher = riskier)
    credit_risk = max(0, min(100, (850 - credit_score) / 5.5))

    # Income risk based on DTI
    if dti_ratio <= 28:
        income_risk = rng.uniform(5, 20)
    elif dti_ratio <= 36:
        income_risk = rng.uniform(20, 40)
    elif dti_ratio <= 43:
        income_risk = rng.uniform(40, 60)
    else:
        income_risk = rng.uniform(60, 90)

    # Collateral risk (LTV for secured, high for unsecured)
    if property_value > 0:
        ltv = (loan_amount / property_value) * 100
        if ltv <= 80:
            collateral_risk = rng.uniform(5, 25)
        elif ltv <= 95:
            collateral_risk = rng.uniform(25, 55)
        else:
            collateral_risk = rng.uniform(55, 85)
    else:
        # Unsecured loan — higher collateral risk
        income_multiple = loan_amount / annual_income if annual_income > 0 else 10
        collateral_risk = min(95, income_multiple * 20 + rng.uniform(10, 30))

    # Fraud risk (simplified)
    fraud_risk = rng.uniform(2, 15)
    if bankruptcies > 0:
        fraud_risk += 10
    if delinquencies > 3:
        fraud_risk += 8

    # Overall score
    overall = (credit_risk * 0.35 + income_risk * 0.30 +
               collateral_risk * 0.25 + fraud_risk * 0.10)

    # Risk tier
    if overall <= 25:
        tier = "low"
    elif overall <= 45:
        tier = "moderate"
    elif overall <= 65:
        tier = "elevated"
    elif overall <= 80:
        tier = "high"
    else:
        tier = "critical"

    # Recommended rate based on risk
    base_rate = 5.5  # Current base
    risk_premium = overall * 0.08
    recommended_rate = round(base_rate + risk_premium, 2)

    # Max approved amount
    if tier in ("low", "moderate"):
        max_amount = loan_amount  # Full amount
    elif tier == "elevated":
        max_amount = loan_amount * 0.85
    elif tier == "high":
        max_amount = loan_amount * 0.65
    else:
        max_amount = 0

    # Risk factors
    factors = []
    if credit_risk > 50:
        factors.append(f"Credit score below average ({credit_score})")
    if income_risk > 50:
        factors.append(f"Elevated DTI ratio ({dti_ratio:.1f}%)")
    if collateral_risk > 50:
        factors.append("Insufficient collateral coverage")
    if fraud_risk > 20:
        factors.append("Elevated fraud indicators")
    if delinquencies > 0:
        factors.append(f"Recent payment delinquencies ({delinquencies})")
    if not factors:
        factors.append("No significant risk factors identified")

    from src.models import RiskScore
    result = RiskScore(
        overall_score=round(overall, 1),
        credit_risk=round(credit_risk, 1),
        income_risk=round(income_risk, 1),
        collateral_risk=round(collateral_risk, 1),
        fraud_risk=round(fraud_risk, 1),
        risk_tier=tier,
        risk_factors=factors,
        recommended_rate=recommended_rate,
        max_approved_amount=round(max_amount, 2),
        risk_summary=f"Overall risk: {overall:.0f}/100 ({tier}). "
                     f"Recommended rate: {recommended_rate}%. "
                     f"Max approved: ${max_amount:,.2f}",
    )
    return result.model_dump()


# ─── Direct call wrappers (for graph nodes) ──────────────────────────

def run_document_verification(app_id: str, purpose: str) -> DocumentVerificationResult:
    data = verify_documents.invoke({"application_id": app_id, "loan_purpose": purpose})
    return DocumentVerificationResult(**data)


def run_credit_check(app_id: str, income: float) -> CreditAnalysisResult:
    data = pull_credit_report.invoke({"application_id": app_id, "annual_income": income})
    return CreditAnalysisResult(**data)


def run_risk_scoring(
    app_id: str, credit_score: int, dti: float, loan_amount: float,
    income: float, purpose: str, property_value: float,
    delinquencies: int, bankruptcies: int,
) -> "RiskScore":
    from src.models import RiskScore
    data = calculate_risk_score.invoke({
        "application_id": app_id,
        "credit_score": credit_score,
        "dti_ratio": dti,
        "loan_amount": loan_amount,
        "annual_income": income,
        "loan_purpose": purpose,
        "property_value": property_value,
        "delinquencies": delinquencies,
        "bankruptcies": bankruptcies,
    })
    return RiskScore(**data)
