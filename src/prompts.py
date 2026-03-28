"""Prompt templates for each loan processing stage.

Each node in the pipeline uses a specialized prompt:
1. Document Verification — summarize doc check results
2. Credit Analysis — interpret credit data and flag concerns
3. Risk Scoring — explain risk assessment
4. Decision — make final loan decision based on all preceding data
"""

from langchain_core.prompts import ChatPromptTemplate


# ─── Document Verification Summary ───────────────────────────────────

DOC_VERIFICATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a loan document specialist. Given document verification results,
provide a clear assessment of the application's documentation status.

Respond in EXACTLY this JSON format (no markdown, no extra text):
{{
    "assessment": "<2 sentence summary of document status>",
    "can_proceed": <true/false>,
    "conditions": ["<any conditions needed to proceed>"],
    "risk_notes": "<any documentation-related risk concerns>"
}}"""),
    ("human", """Application {app_id} ({loan_purpose} loan for ${amount:,.2f}):

Document verification results:
{doc_results}

Provide your assessment as JSON only."""),
])


# ─── Credit Analysis Interpretation ──────────────────────────────────

CREDIT_ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a credit analyst at a lending institution. Given credit report data,
provide an interpretation of the applicant's creditworthiness.

Respond in EXACTLY this JSON format (no markdown, no extra text):
{{
    "creditworthiness": "<excellent/good/fair/poor/very_poor>",
    "strengths": ["<positive credit factors>"],
    "concerns": ["<negative credit factors>"],
    "recommendation": "<1 sentence recommendation for next steps>",
    "max_comfortable_debt": <max additional monthly debt the applicant can handle as float>
}}"""),
    ("human", """Credit analysis for application {app_id}:

Applicant: {applicant_name}
Annual Income: ${income:,.2f}
Requested: ${loan_amount:,.2f} for {loan_purpose}

Credit Report:
{credit_data}

Provide your analysis as JSON only."""),
])


# ─── Risk Assessment Explanation ─────────────────────────────────────

RISK_ASSESSMENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a risk assessment officer. Given the complete risk scoring data,
explain the risk profile and make a preliminary recommendation.

Respond in EXACTLY this JSON format (no markdown, no extra text):
{{
    "risk_explanation": "<2-3 sentence explanation of the risk profile>",
    "mitigating_factors": ["<factors that reduce risk>"],
    "aggravating_factors": ["<factors that increase risk>"],
    "preliminary_decision": "<approve/conditional/deny/refer>",
    "suggested_conditions": ["<conditions for approval if applicable>"],
    "needs_human_review": <true/false>,
    "human_review_reason": "<why human review is needed, empty if not>"
}}"""),
    ("human", """Risk assessment for application {app_id}:

Applicant: {applicant_name} | Income: ${income:,.2f}
Loan: ${loan_amount:,.2f} ({loan_purpose}) for {term_months} months

Document Status: {doc_status}
Credit Tier: {credit_tier} (Score: {credit_score})
DTI Ratio: {dti}%

Risk Scores:
{risk_data}

Provide your assessment as JSON only."""),
])


# ─── Final Decision ──────────────────────────────────────────────────

DECISION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a senior loan officer making the final decision on a loan application.
You have access to all prior analysis: documents, credit, risk, and human review notes.

Respond in EXACTLY this JSON format (no markdown, no extra text):
{{
    "decision": "<approved/conditionally_approved/denied/referred_to_underwriter>",
    "approved_amount": <float, 0 if denied>,
    "approved_rate": <float interest rate, 0 if denied>,
    "approved_term_months": <int, 0 if denied>,
    "conditions": ["<conditions for approval>"],
    "denial_reasons": ["<reasons if denied>"],
    "decision_summary": "<2-3 sentence decision summary>"
}}

Decision guidelines:
- Risk tier "low"/"moderate" + no human rejection = approve at requested or recommended terms
- Risk tier "elevated" = conditionally approve at reduced amount or higher rate
- Risk tier "high" = deny or refer to underwriter
- Risk tier "critical" = deny
- Human review override takes precedence
- If human reviewer rejected, deny regardless of risk tier"""),
    ("human", """FINAL DECISION for application {app_id}:

APPLICANT: {applicant_name}
REQUESTED: ${loan_amount:,.2f} at {term_months} months for {loan_purpose}

DOCUMENT VERIFICATION: {doc_status}
CREDIT: {credit_tier} (Score: {credit_score}, DTI: {dti}%)
RISK: {risk_tier} (Score: {risk_score}/100)
RECOMMENDED RATE: {recommended_rate}%
MAX APPROVED AMOUNT: ${max_approved:,.2f}

HUMAN REVIEW: {human_action}
HUMAN COMMENTS: {human_comments}

Make your final decision as JSON only."""),
])
