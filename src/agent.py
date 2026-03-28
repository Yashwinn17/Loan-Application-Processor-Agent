"""LangGraph agent with SQLite persistence and human-in-the-loop approval.

Architecture:
    ┌──────────────┐
    │    intake     │  ← Validate application
    └──────┬───────┘
           │  checkpoint
    ┌──────┴───────┐
    │  doc_verify   │  ← Verify all required documents
    └──────┬───────┘
           │  checkpoint
    ┌──────┴───────┐
    │ credit_check  │  ← Pull credit report + analyze
    └──────┬───────┘
           │  checkpoint
    ┌──────┴───────┐
    │ risk_scoring  │  ← Calculate comprehensive risk
    └──────┬───────┘
           │  checkpoint
    ┌──────┴───────┐
    │ human_review  │  ← PAUSE: wait for human approval ⏸️
    └──────┬───────┘
           │  checkpoint (resume point)
    ┌──────┴───────┐
    │   decision    │  ← Final automated decision
    └──────┬───────┘
           │
          END

Key LangGraph concepts demonstrated:
1. SQLite checkpointer — state persists across process restarts
2. interrupt_before — graph pauses before human_review node
3. State serialization — full Pydantic state saved/restored
4. Thread-based resume — continue from exact pause point
5. Human-in-the-loop — inject human decisions into graph state
"""

from __future__ import annotations
import json
import logging
import os
from datetime import datetime
from typing import Literal

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from src.models import (
    GraphState, LoanApplication, LoanDecision, HumanReview,
    DocumentVerificationResult, CreditAnalysisResult, RiskScore,
)
from src.tools import run_document_verification, run_credit_check, run_risk_scoring
from src.prompts import (
    DOC_VERIFICATION_PROMPT, CREDIT_ANALYSIS_PROMPT,
    RISK_ASSESSMENT_PROMPT, DECISION_PROMPT,
)
from src.llm_provider import get_llm

logger = logging.getLogger(__name__)


def _get_state_llm(state: GraphState):
    """Get the exact provider selected for this application."""
    return get_llm(state.llm_provider, allow_fallback=False)


# ─── Helper: Parse JSON from LLM ────────────────────────────────────

def _coerce_llm_text(content) -> str:
    """Normalize provider-specific message content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif item.get("type") == "text" and isinstance(item.get("content"), str):
                    parts.append(item["content"])
            else:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if isinstance(content.get("content"), str):
            return content["content"]
    return str(content)


def _parse_json(text) -> dict:
    """Extract JSON from LLM response, stripping markdown fences."""
    text = _coerce_llm_text(text).strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


def _log(state: GraphState, msg: str) -> list[str]:
    """Append timestamped entry to processing log."""
    entry = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    return state.processing_log + [entry]


# ─── Node 1: Intake ─────────────────────────────────────────────────

def intake_node(state: GraphState) -> dict:
    """Validate the loan application and prepare for processing."""
    app = state.application
    logger.info(f"📥 Intake: Application {app.application_id}")

    log = _log(state, f"Application {app.application_id} received. "
               f"Applicant: {app.applicant.name}, "
               f"Amount: ${app.loan.amount:,.2f}, Purpose: {app.loan.purpose}")

    # Basic validation
    if app.loan.amount <= 0:
        return {
            "current_stage": "error",
            "error_message": "Invalid loan amount",
            "processing_log": log + [_log(state, "ERROR: Invalid loan amount")[-1]],
        }

    if app.applicant.annual_income <= 0:
        return {
            "current_stage": "error",
            "error_message": "Invalid income",
            "processing_log": log + [_log(state, "ERROR: Invalid income")[-1]],
        }

    return {
        "current_stage": "document_verification",
        "processing_log": log + [_log(state, "Intake validation passed. Moving to document verification.")[-1]],
        "checkpoint_count": state.checkpoint_count + 1,
    }


# ─── Node 2: Document Verification ──────────────────────────────────

def doc_verify_node(state: GraphState) -> dict:
    """Verify all required documents for the loan type."""
    app = state.application
    logger.info(f"📄 Document Verification: {app.application_id}")

    doc_result = run_document_verification(app.application_id, app.loan.purpose)

    # Get LLM summary
    try:
        llm = _get_state_llm(state)
        chain = DOC_VERIFICATION_PROMPT | llm
        response = chain.invoke({
            "app_id": app.application_id,
            "loan_purpose": app.loan.purpose,
            "amount": app.loan.amount,
            "doc_results": json.dumps(doc_result.model_dump(), indent=2),
        })
        summary = _parse_json(response.content)
        assessment = summary.get("assessment", "Document review complete.")
    except Exception as e:
        logger.warning(f"LLM doc summary failed: {e}")
        assessment = doc_result.verification_notes

    verified_count = sum(1 for c in doc_result.checks if c.status == "verified")
    total = len(doc_result.checks)

    log_entry = (f"Document verification: {verified_count}/{total} verified. "
                 f"Missing: {len(doc_result.missing_documents)}. {assessment}")

    return {
        "doc_verification": doc_result,
        "current_stage": "credit_analysis",
        "processing_log": _log(state, log_entry),
        "checkpoint_count": state.checkpoint_count + 1,
    }


# ─── Node 3: Credit Analysis ────────────────────────────────────────

def credit_check_node(state: GraphState) -> dict:
    """Pull credit report and analyze creditworthiness."""
    app = state.application
    logger.info(f"💳 Credit Analysis: {app.application_id}")

    credit = run_credit_check(app.application_id, app.applicant.annual_income)

    # Get LLM interpretation
    try:
        llm = _get_state_llm(state)
        chain = CREDIT_ANALYSIS_PROMPT | llm
        response = chain.invoke({
            "app_id": app.application_id,
            "applicant_name": app.applicant.name,
            "income": app.applicant.annual_income,
            "loan_amount": app.loan.amount,
            "loan_purpose": app.loan.purpose,
            "credit_data": json.dumps(credit.model_dump(), indent=2),
        })
        analysis = _parse_json(response.content)
        interpretation = analysis.get("recommendation", credit.credit_summary)
    except Exception as e:
        logger.warning(f"LLM credit analysis failed: {e}")
        interpretation = credit.credit_summary

    log_entry = (f"Credit check complete. Score: {credit.credit_report.credit_score} "
                 f"({credit.credit_tier}), DTI: {credit.debt_to_income_ratio}%. "
                 f"{interpretation}")

    return {
        "credit_analysis": credit,
        "current_stage": "risk_scoring",
        "processing_log": _log(state, log_entry),
        "checkpoint_count": state.checkpoint_count + 1,
    }


# ─── Node 4: Risk Scoring ───────────────────────────────────────────

def risk_scoring_node(state: GraphState) -> dict:
    """Calculate comprehensive risk score using all available data."""
    app = state.application
    credit = state.credit_analysis
    logger.info(f"⚠️ Risk Scoring: {app.application_id}")

    risk = run_risk_scoring(
        app_id=app.application_id,
        credit_score=credit.credit_report.credit_score,
        dti=credit.debt_to_income_ratio,
        loan_amount=app.loan.amount,
        income=app.applicant.annual_income,
        purpose=app.loan.purpose,
        property_value=app.loan.property_value,
        delinquencies=credit.credit_report.delinquencies_last_2y,
        bankruptcies=credit.credit_report.bankruptcies,
    )

    # LLM risk explanation
    try:
        llm = _get_state_llm(state)
        chain = RISK_ASSESSMENT_PROMPT | llm
        doc_status = "All verified" if state.doc_verification.all_verified else (
            f"{len(state.doc_verification.missing_documents)} missing documents")
        response = chain.invoke({
            "app_id": app.application_id,
            "applicant_name": app.applicant.name,
            "income": app.applicant.annual_income,
            "loan_amount": app.loan.amount,
            "loan_purpose": app.loan.purpose,
            "term_months": app.loan.term_months,
            "doc_status": doc_status,
            "credit_tier": credit.credit_tier,
            "credit_score": credit.credit_report.credit_score,
            "dti": credit.debt_to_income_ratio,
            "risk_data": json.dumps(risk.model_dump(), indent=2),
        })
        risk_analysis = _parse_json(response.content)
        needs_human = risk_analysis.get("needs_human_review", True)
    except Exception as e:
        logger.warning(f"LLM risk analysis failed: {e}")
        needs_human = True

    log_entry = (f"Risk scoring complete. Overall: {risk.overall_score}/100 ({risk.risk_tier}). "
                 f"Rate: {risk.recommended_rate}%. Max approved: ${risk.max_approved_amount:,.2f}")

    return {
        "risk_score": risk,
        "current_stage": "human_review",
        "processing_log": _log(state, log_entry),
        "is_paused": True,
        "pause_reason": "Awaiting human review and approval",
        "checkpoint_count": state.checkpoint_count + 1,
    }


# ─── Node 5: Human Review Gate ──────────────────────────────────────

def human_review_node(state: GraphState) -> dict:
    """Human-in-the-loop approval gate.

    This node is where the graph PAUSES using interrupt_before.
    The graph serializes its entire state to SQLite, then stops.

    When a human provides their review (via Streamlit UI or CLI),
    the state is updated with the HumanReview and the graph resumes
    from this exact checkpoint.
    """
    logger.info(f"👤 Human Review: {state.application.application_id}")

    review = state.human_review
    if review is None or review.action == "pending":
        # Still waiting — this shouldn't normally be reached if interrupt works
        return {
            "is_paused": True,
            "pause_reason": "Awaiting human review",
            "processing_log": _log(state, "Paused: Waiting for human reviewer."),
        }

    log_entry = (f"Human review by {review.reviewer_name}: {review.action.upper()}. "
                 f"Comments: {review.comments}")

    if review.action == "reject":
        return {
            "current_stage": "complete",
            "is_paused": False,
            "decision": LoanDecision(
                decision="denied",
                approved_amount=0,
                approved_rate=0,
                approved_term_months=0,
                denial_reasons=[f"Rejected by reviewer: {review.comments}"],
                decision_summary=f"Application denied by human reviewer {review.reviewer_name}.",
            ),
            "processing_log": _log(state, log_entry),
            "checkpoint_count": state.checkpoint_count + 1,
        }

    if review.action == "request_changes":
        return {
            "is_paused": True,
            "pause_reason": f"Changes requested: {review.comments}",
            "processing_log": _log(state, log_entry),
        }

    # Approved — proceed to automated decision
    return {
        "current_stage": "decision",
        "is_paused": False,
        "processing_log": _log(state, log_entry + " Proceeding to final decision."),
        "checkpoint_count": state.checkpoint_count + 1,
    }


# ─── Node 6: Final Decision ─────────────────────────────────────────

def decision_node(state: GraphState) -> dict:
    """Make the final loan decision using all gathered data."""
    app = state.application
    logger.info(f"✅ Final Decision: {app.application_id}")

    try:
        llm = _get_state_llm(state)
        chain = DECISION_PROMPT | llm

        doc_status = "All verified" if state.doc_verification.all_verified else (
            f"{len(state.doc_verification.missing_documents)} docs missing")

        human_action = state.human_review.action if state.human_review else "not reviewed"
        human_comments = state.human_review.comments if state.human_review else "none"

        response = chain.invoke({
            "app_id": app.application_id,
            "applicant_name": app.applicant.name,
            "loan_amount": app.loan.amount,
            "term_months": app.loan.term_months,
            "loan_purpose": app.loan.purpose,
            "doc_status": doc_status,
            "credit_tier": state.credit_analysis.credit_tier,
            "credit_score": state.credit_analysis.credit_report.credit_score,
            "dti": state.credit_analysis.debt_to_income_ratio,
            "risk_tier": state.risk_score.risk_tier,
            "risk_score": state.risk_score.overall_score,
            "recommended_rate": state.risk_score.recommended_rate,
            "max_approved": state.risk_score.max_approved_amount,
            "human_action": human_action,
            "human_comments": human_comments,
        })

        decision_data = _parse_json(response.content)
        decision = LoanDecision(**decision_data)

    except Exception as e:
        logger.error(f"LLM decision failed: {e}")
        # Fallback: rule-based decision
        risk = state.risk_score
        if risk.risk_tier in ("low", "moderate"):
            decision = LoanDecision(
                decision="approved",
                approved_amount=app.loan.amount,
                approved_rate=risk.recommended_rate,
                approved_term_months=app.loan.term_months,
                conditions=["Standard terms apply"],
                decision_summary=f"Approved based on {risk.risk_tier} risk profile.",
            )
        elif risk.risk_tier == "elevated":
            decision = LoanDecision(
                decision="conditionally_approved",
                approved_amount=risk.max_approved_amount,
                approved_rate=risk.recommended_rate,
                approved_term_months=app.loan.term_months,
                conditions=["Reduced amount", "Higher rate applies"],
                decision_summary=f"Conditionally approved at reduced amount.",
            )
        else:
            decision = LoanDecision(
                decision="denied",
                approved_amount=0,
                approved_rate=0,
                approved_term_months=0,
                denial_reasons=[f"Risk tier: {risk.risk_tier}"],
                decision_summary=f"Denied due to {risk.risk_tier} risk profile.",
            )

    log_entry = (f"FINAL DECISION: {decision.decision.upper()}. "
                 f"Amount: ${decision.approved_amount:,.2f}, "
                 f"Rate: {decision.approved_rate}%, "
                 f"Term: {decision.approved_term_months}mo. "
                 f"{decision.decision_summary}")

    return {
        "decision": decision,
        "current_stage": "complete",
        "processing_log": _log(state, log_entry),
        "checkpoint_count": state.checkpoint_count + 1,
    }


# ─── Routing ─────────────────────────────────────────────────────────

def route_after_intake(state: GraphState) -> str:
    if state.current_stage == "error":
        return END
    return "doc_verify"


def route_after_human_review(state: GraphState) -> str:
    if state.current_stage == "complete":
        return END  # Human rejected
    if state.current_stage == "decision":
        return "decision"
    return END  # Fallback


# ─── Build Graph ─────────────────────────────────────────────────────

def get_checkpointer():
    """Get the appropriate checkpointer.

    Uses SQLite for persistence if langgraph-checkpoint-sqlite is installed,
    otherwise falls back to in-memory MemorySaver.

    SQLite checkpointer saves state to disk — survives process restarts.
    MemorySaver is fine for development/demo but lost on restart.
    """
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        import sqlite3

        db_path = os.getenv("CHECKPOINT_DB", "checkpoints.db")
        conn = sqlite3.connect(db_path, check_same_thread=False)
        saver = SqliteSaver(conn)
        logger.info(f"Using SQLite checkpointer: {db_path}")
        return saver
    except ImportError:
        logger.info("SQLite checkpointer not available, using MemorySaver")
        return MemorySaver()


def build_graph(checkpointer=None):
    """Build the loan processing LangGraph with persistence.

    The graph uses interrupt_before on the human_review node to pause
    execution and wait for human input before continuing.
    """
    if checkpointer is None:
        checkpointer = get_checkpointer()

    graph = StateGraph(GraphState)

    # Add nodes
    graph.add_node("intake", intake_node)
    graph.add_node("doc_verify", doc_verify_node)
    graph.add_node("credit_check", credit_check_node)
    graph.add_node("risk_scoring", risk_scoring_node)
    graph.add_node("human_review", human_review_node)
    graph.add_node("decision", decision_node)

    # Edges: sequential pipeline
    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", route_after_intake, {"doc_verify": "doc_verify", END: END})
    graph.add_edge("doc_verify", "credit_check")
    graph.add_edge("credit_check", "risk_scoring")
    graph.add_edge("risk_scoring", "human_review")
    graph.add_conditional_edges("human_review", route_after_human_review,
                                {"decision": "decision", END: END})
    graph.add_edge("decision", END)

    # Compile with checkpointer and interrupt
    compiled = graph.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_review"],  # PAUSE here for human approval
    )

    return compiled


# ─── Runner Functions ────────────────────────────────────────────────

def start_application(
    application: LoanApplication,
    thread_id: str = None,
    llm_provider: Literal["ollama", "gemini"] = "gemini",
) -> dict:
    """Start processing a new loan application.

    Returns the graph state (will be paused at human_review).
    The thread_id is used to resume later.
    """
    if thread_id is None:
        thread_id = f"loan_{application.application_id}"

    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = GraphState(
        application=application,
        llm_provider=llm_provider,
        thread_id=thread_id,
    )

    # Run until it hits the interrupt_before on human_review
    result = graph.invoke(initial_state, config=config)
    return result


def resume_with_review(thread_id: str, review: HumanReview) -> dict:
    """Resume a paused application with human review.

    The graph picks up from the exact checkpoint where it paused,
    injects the human review, and continues to the decision node.
    """
    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id}}

    # Update state with human review then resume
    graph.update_state(config, {
        "human_review": review,
        "is_paused": False,
    })

    # Continue execution from the checkpoint
    result = graph.invoke(None, config=config)
    return result


def get_application_state(thread_id: str) -> dict | None:
    """Get the current state of an application by thread ID."""
    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id}}

    try:
        snapshot = graph.get_state(config)
        if snapshot and snapshot.values:
            return snapshot.values
        return None
    except Exception:
        return None
