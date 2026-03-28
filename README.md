# 🏦 Loan Application Processor Agent

**Day 11 of 84 — Agentic AI Engineer Blueprint**

> I built a loan processor that pauses for human approval and remembers where it left off.

A LangGraph-powered multi-step loan review pipeline with SQLite checkpointing and human-in-the-loop approval gates. The pipeline processes applications through document verification, credit analysis, risk scoring, pauses for human review, then renders a final decision — all with full state persistence.

## 🎯 What This Demonstrates

| Concept | Implementation |
|---------|---------------|
| **SQLite Checkpointing** | Full pipeline state persists to disk across restarts |
| **`interrupt_before`** | Graph pauses before human_review node automatically |
| **State Serialization** | Pydantic models serialize/deserialize through checkpoints |
| **`update_state`** | Human decisions injected into paused graph state |
| **`invoke(None)` Resume** | Graph continues from exact checkpoint after pause |
| **Human-in-the-Loop** | Human approval gate between automated stages |

## 🏗️ Architecture

```
START
  │
  ├── intake              ← Validate application
  │     │ checkpoint
  ├── doc_verify          ← Verify required documents
  │     │ checkpoint
  ├── credit_check        ← Pull credit report + LLM analysis
  │     │ checkpoint
  ├── risk_scoring        ← Calculate comprehensive risk
  │     │ checkpoint
  ├── ⏸️ human_review     ← PAUSE: interrupt_before
  │     │                    State saved to SQLite
  │     │                    Human provides approve/reject/changes
  │     │ checkpoint (resume)
  ├── decision            ← Final automated decision
  │
  END
```

### Pause/Resume Flow

```python
# 1. Start — runs intake → doc → credit → risk → PAUSE
result = start_application(application, thread_id="loan_123")
# State is now checkpointed to SQLite

# 2. Later (minutes, hours, or after restart)
review = HumanReview(action="approve", reviewer_name="Jane", comments="LGTM")
result = resume_with_review("loan_123", review)
# Graph resumes from checkpoint → human_review → decision → END
```

## 📁 Project Structure

```
loan-application-processor/
├── src/
│   ├── __init__.py         ← Package init
│   ├── models.py           ← Pydantic models (fully serializable)
│   ├── llm_provider.py     ← Provider Factory (Ollama → Gemini)
│   ├── tools.py            ← Simulated APIs (docs, credit, risk)
│   ├── prompts.py          ← LLM prompt templates per stage
│   └── agent.py            ← LangGraph + SQLite checkpointer
├── tests/
│   └── test_processor.py   ← Unit + integration tests
├── app.py                  ← Streamlit dashboard with pause/resume UI
├── .env                    ← Configuration
├── requirements.txt        ← Dependencies
└── README.md
```

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Ollama (`ollama serve` + `ollama pull llama3.1:8b`) OR Gemini API key

### Setup
```bash
git clone https://github.com/YOUR_USERNAME/loan-application-processor.git
cd loan-application-processor
pip install -r requirements.txt
cp .env.example .env  # Edit with your config
```

### Run
```bash
streamlit run app.py
```

### Tests
```bash
python -m pytest tests/ -v -m "not integration"    # Unit tests
python -m pytest tests/ -v -m integration           # Full pipeline
```

## 🔑 Key LangGraph Patterns

### 1. SQLite Checkpointing
```python
from langgraph.checkpoint.sqlite import SqliteSaver
saver = SqliteSaver(sqlite3.connect("checkpoints.db"))
graph = workflow.compile(checkpointer=saver)
```

### 2. interrupt_before for Human-in-the-Loop
```python
compiled = graph.compile(
    checkpointer=saver,
    interrupt_before=["human_review"],  # Pause HERE
)
```

### 3. State Update + Resume
```python
# Inject human decision into checkpointed state
graph.update_state(config, {"human_review": review})
# Resume from checkpoint
result = graph.invoke(None, config=config)
```

### 4. Thread-Based State Isolation
```python
config = {"configurable": {"thread_id": "loan_ABC123"}}
# Each application gets its own checkpoint thread
```

## 📊 Pipeline Stages

| Stage | Input | Output | LLM Role |
|-------|-------|--------|----------|
| **Intake** | Application form | Validation result | None (rule-based) |
| **Doc Verify** | App ID + purpose | Verification per doc | Summarize status |
| **Credit Check** | App ID + income | Full credit report | Interpret creditworthiness |
| **Risk Scoring** | All prior data | Risk scores (4 dimensions) | Explain risk profile |
| **Human Review** | ⏸️ PAUSE | Human approve/reject | None (human decision) |
| **Decision** | All data + human input | Final loan decision | Make/justify decision |

## 🚀 Next Level
- [ ] Document OCR with Textract/Document AI for actual loan PDFs
- [ ] Real credit bureau API integration
- [ ] Multi-reviewer approval chains
- [ ] Email notifications on pause/decision
- [ ] Audit trail with immutable checkpoint history

## 🔧 Tech Stack
- **LangGraph** — Stateful graphs, checkpointing, interrupts
- **SQLite** — Persistent state storage
- **LangChain** — LLM orchestration
- **Ollama** — Local LLM (llama3.1:8b)
- **Pydantic v2** — Serializable data models
- **Streamlit** — Dashboard with pause/resume UI
- **Plotly** — Risk visualization

---

*Part of the 84-Day Agentic AI Engineer Blueprint — building one AI agent per day.*
