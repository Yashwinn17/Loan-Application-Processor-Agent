"""Streamlit dashboard for Loan Application Processor.

Features:
- Submit new loan applications
- Watch pipeline progress through stages
- Pause at human review gate
- Provide human approval/rejection
- Resume processing to final decision
- View complete processing timeline

Run: streamlit run app.py
"""

import streamlit as st
import json
import time
import uuid
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")

from src.agent import start_application, resume_with_review, get_application_state, build_graph
from src.models import (
    LoanApplication, Applicant, LoanRequest,
    HumanReview, GraphState,
)

# ─── Page Config ─────────────────────────────────────────────────────

st.set_page_config(
    page_title="Loan Application Processor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .stage-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.82em;
        font-weight: 600;
    }
    .stage-complete { background: rgba(0,204,150,0.15); color: #00cc96; border: 1px solid #00cc96; }
    .stage-active { background: rgba(99,102,241,0.15); color: #818cf8; border: 1px solid #818cf8; }
    .stage-pending { background: rgba(100,100,100,0.15); color: #888; border: 1px solid #555; }
    .stage-paused { background: rgba(255,166,0,0.15); color: #ffa600; border: 1px solid #ffa600; }
</style>
""", unsafe_allow_html=True)


# ─── Session State Init ─────────────────────────────────────────────

if "app_state" not in st.session_state:
    st.session_state.app_state = None
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "processing_complete" not in st.session_state:
    st.session_state.processing_complete = False
if "llm_provider" not in st.session_state:
    st.session_state.llm_provider = "gemini"


# ─── Sidebar: Application Form ──────────────────────────────────────

st.sidebar.title("🏦 New Application")

with st.sidebar.form("loan_form"):
    st.markdown("### Model Provider")
    llm_provider = st.selectbox(
        "LLM Provider",
        ["gemini", "ollama"],
        index=0 if st.session_state.llm_provider == "gemini" else 1,
        help="Choose which provider this application should use.",
    )

    st.markdown("### Applicant Info")
    name = st.text_input("Full Name", value="John Smith")
    ssn4 = st.text_input("SSN (last 4)", value="4532", max_chars=4)
    email = st.text_input("Email", value="john.smith@email.com")
    income = st.number_input("Annual Income ($)", value=85000, min_value=0, step=5000)
    employment = st.selectbox("Employment", ["employed", "self_employed", "unemployed", "retired"])
    employer = st.text_input("Employer", value="Acme Corp")
    years_emp = st.number_input("Years Employed", value=5.0, min_value=0.0, step=0.5)

    st.markdown("### Loan Details")
    amount = st.number_input("Loan Amount ($)", value=250000, min_value=1000, step=5000)
    purpose = st.selectbox("Purpose", [
        "home_purchase", "refinance", "auto", "personal",
        "business", "education", "debt_consolidation"
    ])
    term = st.selectbox("Term (months)", [60, 120, 180, 240, 300, 360], index=3)
    property_val = st.number_input("Property Value ($)", value=320000, min_value=0, step=5000)

    submitted = st.form_submit_button("🚀 Submit Application", width="stretch")


# ─── Main Content ────────────────────────────────────────────────────

st.title("🏦 Loan Application Processor")
st.markdown("*Resumable pipeline with human-in-the-loop approval — powered by LangGraph persistence*")

# ─── Pipeline Stages Visual ──────────────────────────────────────────

def render_pipeline_stages(current_stage: str, is_paused: bool):
    """Render the pipeline progress bar."""
    stages = [
        ("intake", "📥 Intake"),
        ("document_verification", "📄 Documents"),
        ("credit_analysis", "💳 Credit"),
        ("risk_scoring", "⚠️ Risk"),
        ("human_review", "👤 Human Review"),
        ("decision", "✅ Decision"),
        ("complete", "🏁 Complete"),
    ]

    stage_order = [s[0] for s in stages]
    current_idx = stage_order.index(current_stage) if current_stage in stage_order else -1

    cols = st.columns(len(stages))
    for i, (stage_key, label) in enumerate(stages):
        with cols[i]:
            if i < current_idx:
                st.markdown(f'<div class="stage-badge stage-complete">{label}</div>', unsafe_allow_html=True)
            elif i == current_idx:
                if is_paused:
                    st.markdown(f'<div class="stage-badge stage-paused">⏸️ {label}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="stage-badge stage-active">{label}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="stage-badge stage-pending">{label}</div>', unsafe_allow_html=True)


# ─── Submit New Application ──────────────────────────────────────────

if submitted:
    app_id = f"LOAN-{uuid.uuid4().hex[:8].upper()}"
    thread_id = f"loan_{app_id}"

    application = LoanApplication(
        application_id=app_id,
        applicant=Applicant(
            name=name,
            ssn_last4=ssn4,
            email=email,
            annual_income=income,
            employment_status=employment,
            employer_name=employer,
            years_employed=years_emp,
        ),
        loan=LoanRequest(
            amount=amount,
            purpose=purpose,
            term_months=term,
            property_value=property_val,
        ),
    )

    with st.status("Processing loan application...", expanded=True) as status:
        st.write(f"📥 Application {app_id} submitted")
        st.write("📄 Running document verification...")
        start_time = time.time()

        try:
            result = start_application(application, thread_id, llm_provider=llm_provider)
            elapsed = time.time() - start_time

            st.session_state.app_state = result
            st.session_state.thread_id = thread_id
            st.session_state.processing_complete = False
            st.session_state.llm_provider = llm_provider

            if result.get("is_paused"):
                status.update(label=f"⏸️ Paused at human review ({elapsed:.1f}s)", state="complete")
            else:
                status.update(label=f"✅ Processing complete ({elapsed:.1f}s)", state="complete")

        except Exception as e:
            status.update(label="❌ Processing failed", state="error")
            st.error(f"Error: {str(e)}")
            st.info(f"Make sure the selected provider '{llm_provider}' is configured and available.")


# ─── Display State ───────────────────────────────────────────────────

state = st.session_state.app_state
if state is None:
    st.info("👈 Fill out the loan application form and click Submit to begin.")

    st.markdown("### How It Works")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 1️⃣ Automated Pipeline")
        st.markdown("Document verification, credit analysis, and risk scoring run automatically with LLM analysis at each stage.")
    with col2:
        st.markdown("#### 2️⃣ Human-in-the-Loop")
        st.markdown("Pipeline **pauses** at human review. State is checkpointed to SQLite. Resume anytime — even after restart.")
    with col3:
        st.markdown("#### 3️⃣ Final Decision")
        st.markdown("After human approval, the system makes a final automated decision incorporating all data and human input.")

    st.markdown("---")
    st.markdown("""
    ```
    intake → doc_verify → credit_check → risk_scoring → ⏸️ HUMAN REVIEW → decision → END
                                                          │
                                                    SQLite checkpoint
                                                    (survives restart)
    ```
    """)
    st.stop()

# Handle both dict and GraphState
if isinstance(state, dict):
    current_stage = state.get("current_stage", "intake")
    is_paused = state.get("is_paused", False)
    app_data = state.get("application")
    if isinstance(app_data, dict):
        app_data = LoanApplication(**app_data)
    elif isinstance(app_data, LoanApplication):
        pass
    else:
        app_data = None
else:
    current_stage = state.current_stage
    is_paused = state.is_paused
    app_data = state.application

if isinstance(state, dict):
    selected_provider = state.get("llm_provider", st.session_state.llm_provider)
else:
    selected_provider = getattr(state, "llm_provider", st.session_state.llm_provider)


# ─── Pipeline Progress ───────────────────────────────────────────────

st.markdown("---")
render_pipeline_stages(current_stage, is_paused)
st.markdown("---")

# ─── Application Summary ─────────────────────────────────────────────

if app_data:
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Application ID", app_data.application_id)
    with col2:
        st.metric("Applicant", app_data.applicant.name)
    with col3:
        st.metric("Loan Amount", f"${app_data.loan.amount:,.0f}")
    with col4:
        st.metric("Purpose", app_data.loan.purpose.replace("_", " ").title())
    with col5:
        st.metric("LLM Provider", str(selected_provider).title())


# ─── Stage Results ────────────────────────────────────────────────────

def get_field(state, field, default=None):
    if isinstance(state, dict):
        val = state.get(field, default)
        return val
    return getattr(state, field, default)


# Document Verification
doc_v = get_field(state, "doc_verification")
if doc_v:
    if isinstance(doc_v, dict):
        from src.models import DocumentVerificationResult
        doc_v = DocumentVerificationResult(**doc_v)
    st.markdown("### 📄 Document Verification")
    cols = st.columns(4)
    verified = sum(1 for c in doc_v.checks if c.status == "verified")
    missing = sum(1 for c in doc_v.checks if c.status == "missing")
    needs_review = sum(1 for c in doc_v.checks if c.status == "needs_review")
    invalid = sum(1 for c in doc_v.checks if c.status == "invalid")

    with cols[0]:
        st.metric("Verified", f"{verified}/{len(doc_v.checks)}")
    with cols[1]:
        st.metric("Missing", missing)
    with cols[2]:
        st.metric("Needs Review", needs_review)
    with cols[3]:
        st.metric("Invalid", invalid)

    with st.expander("Document Details"):
        for check in doc_v.checks:
            icon = {"verified": "✅", "missing": "❌", "needs_review": "⚠️", "invalid": "🚫"}.get(check.status, "❓")
            st.markdown(f"{icon} **{check.document_type}** — {check.status}: {check.details}")


# Credit Analysis
credit = get_field(state, "credit_analysis")
if credit:
    if isinstance(credit, dict):
        from src.models import CreditAnalysisResult
        credit = CreditAnalysisResult(**credit)
    st.markdown("### 💳 Credit Analysis")
    cols = st.columns(4)
    with cols[0]:
        score = credit.credit_report.credit_score
        color = "#00cc96" if score >= 700 else ("#ffa600" if score >= 620 else "#ff4b4b")
        st.metric("Credit Score", score)
    with cols[1]:
        st.metric("Credit Tier", credit.credit_tier.title())
    with cols[2]:
        st.metric("DTI Ratio", f"{credit.debt_to_income_ratio}%")
    with cols[3]:
        st.metric("Utilization", f"{credit.credit_report.credit_utilization_pct}%")

    if credit.credit_flags:
        with st.expander("Credit Flags"):
            for flag in credit.credit_flags:
                st.warning(flag)


# Risk Score
risk = get_field(state, "risk_score")
if risk:
    if isinstance(risk, dict):
        from src.models import RiskScore
        risk = RiskScore(**risk)
    st.markdown("### ⚠️ Risk Assessment")

    cols = st.columns(5)
    with cols[0]:
        st.metric("Overall Risk", f"{risk.overall_score}/100")
    with cols[1]:
        st.metric("Risk Tier", risk.risk_tier.title())
    with cols[2]:
        st.metric("Recommended Rate", f"{risk.recommended_rate}%")
    with cols[3]:
        st.metric("Max Approved", f"${risk.max_approved_amount:,.0f}")
    with cols[4]:
        st.metric("Credit Risk", f"{risk.credit_risk}/100")

    col1, col2 = st.columns(2)
    with col1:
        import plotly.graph_objects as go
        fig = go.Figure(go.Bar(
            x=[risk.credit_risk, risk.income_risk, risk.collateral_risk, risk.fraud_risk],
            y=["Credit", "Income", "Collateral", "Fraud"],
            orientation="h",
            marker_color=["#ef4444" if v > 60 else "#ffa600" if v > 35 else "#00cc96"
                          for v in [risk.credit_risk, risk.income_risk, risk.collateral_risk, risk.fraud_risk]],
            text=[f"{v:.0f}" for v in [risk.credit_risk, risk.income_risk, risk.collateral_risk, risk.fraud_risk]],
            textposition="outside",
        ))
        fig.update_layout(
            title="Risk Breakdown",
            xaxis_title="Risk Score (0-100)",
            plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
            font_color="#e0e0e0", height=250,
            xaxis_range=[0, 100],
        )
        st.plotly_chart(fig, width="stretch")

    with col2:
        if risk.risk_factors:
            st.markdown("**Risk Factors:**")
            for factor in risk.risk_factors:
                st.markdown(f"- {factor}")


# ─── Human Review Gate ───────────────────────────────────────────────

if is_paused and current_stage == "human_review":
    st.markdown("---")
    st.markdown("### 👤 Human Review Required")
    st.warning("⏸️ Pipeline is **PAUSED**. State has been checkpointed. Review the data above and provide your decision.")
    st.info("💾 This state is persisted — you can close this browser and come back later to resume.")

    with st.form("human_review_form"):
        reviewer_name = st.text_input("Reviewer Name", value="Senior Underwriter")
        action = st.radio(
            "Decision",
            ["approve", "reject", "request_changes"],
            format_func=lambda x: {"approve": "✅ Approve — proceed to final decision",
                                   "reject": "❌ Reject — deny the application",
                                   "request_changes": "🔄 Request Changes — send back for revision"}.get(x, x),
        )
        comments = st.text_area("Review Comments", placeholder="Enter your review notes...")
        override = st.text_input("Override Decision (optional)", placeholder="Leave blank to use AI recommendation")

        review_submitted = st.form_submit_button("📝 Submit Review", width="stretch")

    if review_submitted:
        review = HumanReview(
            reviewer_name=reviewer_name,
            action=action,
            comments=comments,
            reviewed_at=datetime.now().isoformat(),
            override_decision=override,
        )

        with st.status("Resuming pipeline with human review...", expanded=True) as status:
            st.write(f"👤 Review: {action.upper()} by {reviewer_name}")
            start_time = time.time()

            try:
                result = resume_with_review(st.session_state.thread_id, review)
                elapsed = time.time() - start_time
                st.session_state.app_state = result
                st.session_state.processing_complete = True
                status.update(label=f"✅ Decision complete ({elapsed:.1f}s)", state="complete")
                st.rerun()
            except Exception as e:
                status.update(label="❌ Resume failed", state="error")
                st.error(f"Error: {str(e)}")


# ─── Final Decision ──────────────────────────────────────────────────

decision = get_field(state, "decision")
if decision:
    if isinstance(decision, dict):
        from src.models import LoanDecision
        decision = LoanDecision(**decision)
    st.markdown("---")
    st.markdown("### 🏁 Final Decision")

    decision_colors = {
        "approved": "#00cc96",
        "conditionally_approved": "#ffa600",
        "denied": "#ff4b4b",
        "referred_to_underwriter": "#818cf8",
    }
    color = decision_colors.get(decision.decision, "#888")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"**Decision:** <span style='color:{color};font-size:1.2em;font-weight:700;'>"
                     f"{decision.decision.replace('_', ' ').upper()}</span>", unsafe_allow_html=True)
    with col2:
        st.metric("Approved Amount", f"${decision.approved_amount:,.0f}")
    with col3:
        st.metric("Interest Rate", f"{decision.approved_rate}%")
    with col4:
        st.metric("Term", f"{decision.approved_term_months} months")

    st.info(decision.decision_summary)

    if decision.conditions:
        st.markdown("**Conditions:**")
        for c in decision.conditions:
            st.markdown(f"- {c}")

    if decision.denial_reasons:
        st.markdown("**Denial Reasons:**")
        for r in decision.denial_reasons:
            st.error(r)


# ─── Processing Log ──────────────────────────────────────────────────

log = get_field(state, "processing_log", [])
if log:
    st.markdown("---")
    st.markdown("### 📋 Processing Timeline")
    for entry in log:
        st.markdown(f"`{entry}`")

    checkpoint_count = get_field(state, "checkpoint_count", 0)
    st.markdown(f"**Checkpoints saved:** {checkpoint_count}")


# ─── Sidebar Info ────────────────────────────────────────────────────

st.sidebar.markdown("---")
st.sidebar.markdown("### 🏗️ Architecture")
st.sidebar.markdown("""
**LangGraph Persistence**
- `interrupt_before` pauses at human review
- SQLite checkpointer saves full state
- `update_state` injects human decisions
- `invoke(None)` resumes from checkpoint
""")
st.sidebar.markdown("---")
st.sidebar.markdown("### 📅 Day 11 of 84")
st.sidebar.markdown("*Checkpointing, persistence, resumable workflows*")
