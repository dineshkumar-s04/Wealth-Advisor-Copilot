"""Wealth Advisor Copilot -- API.

Flow contract
-------------
The recommendation is generated exactly ONCE, at POST /recommendations, and
persisted. Every subsequent step (explain, compliance, report, PDF) operates
on that stored row and caches its output against it.

This is the fix for the original design, where each endpoint independently
called `generate_recommendation()`. Because the model is non-deterministic,
that produced a different recommendation per endpoint: the advisor read one
version, the compliance check cleared a second, and the client received a
PDF of a third. The approval gate logged a row while an unrelated document
went out the door.

Artefacts are cached, so re-clicking a button costs nothing and cannot
produce a second, divergent answer. Pass `refresh=true` to deliberately
regenerate.
"""

from io import BytesIO

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
import json
import logging
import os
from datetime import timedelta

from backend.compliance_checker import check_compliance
from backend.compliance_rules import FAIL as RULE_FAIL
from backend.compliance_rules import evaluate as evaluate_rules
from backend.database import ensure_schema, get_db
from backend.explanation_generator import generate_explanation
from backend.llm import (
    MODEL_NAME,
    LLMConfigError,
    LLMUnavailableError,
    describe,
)
from backend.models import (
    STATUS_APPROVED,
    STATUS_DRAFT,
    STATUS_SUPERSEDED,
    Recommendation,
    utcnow,
)
from backend.pdf_generator import create_pdf
from backend.recommendation import generate_recommendation
from backend.report_generator import generate_report
from backend.revision_generator import revise_recommendation
from backend.sample_data import clients

ensure_schema()

app = FastAPI(
    title="Wealth Advisor Copilot",
    description="Advisor-in-the-loop investment recommendations with an audit trail.",
    version="2.0.0",
)

logger = logging.getLogger(__name__)

# Recommendations creatable per rolling 24 hours. 0 disables the cap.
#
# On the free Gemini tier this protects demo quota rather than money: without
# it, one person clicking Generate in a loop exhausts the day's requests and
# every later call returns 429 mid-demo. It is not a rate limiter and not a
# security control -- there is no per-user attribution to limit against.
DAILY_GENERATION_CAP = int(os.getenv("DAILY_GENERATION_CAP", "0"))


def _check_generation_cap(db: Session) -> None:
    """Refuse a new row once the rolling-24h budget is spent.

    Counting rows rather than model calls: every artefact after generation is
    cached against a row that already exists, so the row count bounds total
    spend at roughly four calls each. Only two endpoints create rows, and both
    generate -- POST /recommendations and .../revise -- so capping row creation
    caps the whole surface.

    Rolling 24 hours rather than calendar-day, so a demo at 23:50 does not get
    a fresh budget ten minutes later.
    """
    if DAILY_GENERATION_CAP <= 0:
        return

    since = utcnow() - timedelta(hours=24)
    used = (
        db.query(Recommendation)
        .filter(Recommendation.created_at >= since)
        .count()
    )

    if used >= DAILY_GENERATION_CAP:
        raise HTTPException(
            429,
            f"Daily generation limit reached ({DAILY_GENERATION_CAP} in 24 "
            f"hours). Existing recommendations remain fully usable -- "
            f"explain, compliance, report and PDF all read stored text. "
            f"Try again later.",
        )
        
# MODEL_NAME is imported from backend.llm, which owns provider selection. It
# is recorded on every row so the audit trail states which model produced the
# advice -- switching provider does not rewrite history.


# =====================================================================
# Error mapping
# =====================================================================
# Registered centrally so no endpoint needs its own try/except. Previously any
# provider failure surfaced as an unhandled 500 with no actionable detail.

@app.exception_handler(LLMUnavailableError)
def handle_llm_unavailable(request: Request, exc: LLMUnavailableError):
    """Transient upstream failure -- the advisor should just try again."""
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(LLMConfigError)
def handle_llm_config(request: Request, exc: LLMConfigError):
    """Misconfiguration -- retrying will not help, so say so plainly."""
    return JSONResponse(
        status_code=500,
        content={"detail": f"Server configuration error: {exc}"},
    )

@app.exception_handler(SQLAlchemyError)
def handle_database_error(request: Request, exc: SQLAlchemyError):
    """Any unhandled database failure.

    The detail is deliberately generic. SQLAlchemy's messages quote the
    failing SQL, which on a public URL is schema disclosure -- and the advisor
    cannot act on it anyway. The real exception goes to the log.

    Distinct from the LLM handlers above because the remedy differs: a 503
    means retry the step, this means the write did not happen.
    """
    logger.exception(
        "Unhandled database error on %s %s", request.method, request.url.path
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "A database error occurred. The request was not saved."},
    )

# =====================================================================
# Request schemas
# =====================================================================

class CreateRecommendationRequest(BaseModel):
    client_id: int


class ReviseRequest(BaseModel):
    feedback: str = Field(min_length=1)


class ApproveRequest(BaseModel):
    advisor_feedback: str = ""

    # Required only when the deterministic rules returned FAIL. Recorded on the
    # record so the audit trail shows who overrode which finding, and why.
    override_reason: str = ""


# =====================================================================
# Helpers
# =====================================================================

def _find_client(client_id: int) -> dict:
    client = next((c for c in clients if c["id"] == client_id), None)
    if client is None:
        raise HTTPException(404, f"Client {client_id} not found")
    return client


def _apply_rules(record: Recommendation) -> None:
    """Run the deterministic checks and store the result on the record.

    Cheap and offline -- no model call -- so it runs automatically on every
    generation and revision rather than waiting for the advisor to ask.
    """
    evaluation = evaluate_rules(record.client_snapshot(), record.content)
    record.rule_status = evaluation.status
    record.rule_findings = json.dumps(evaluation.to_dict())


def _payload(record: Recommendation, *generated: str) -> dict:
    """Serialise a record, noting if any generation needed a retry.

    `generated` holds the GeneratedText objects just produced. They carry an
    `attempts` count, which is transient response metadata rather than part of
    the audit record -- so it is reported to the UI but not persisted.
    """
    data = record.to_dict()

    attempts = max(
        (getattr(text, "attempts", 1) for text in generated),
        default=1,
    )
    if attempts > 1:
        data["generation_attempts"] = attempts

    return data


def _get_record(db: Session, rec_id: int) -> Recommendation:
    record = db.get(Recommendation, rec_id)
    if record is None:
        raise HTTPException(404, f"Recommendation {rec_id} not found")
    return record


# =====================================================================
# Basics
# =====================================================================

@app.get("/")
def home():
    return {"message": "Wealth Advisor Copilot API is running!"}


@app.get("/health")
def health():
    """Config check. Reports whether a key is present, never its value."""
    return {"status": "ok", "llm": describe()}


@app.get("/clients")
def get_clients():
    return clients


# =====================================================================
# Recommendation lifecycle
# =====================================================================

@app.post("/recommendations", status_code=201)
def create_recommendation(
    body: CreateRecommendationRequest,
    db: Session = Depends(get_db),
):
    """Generate advice and persist it. The ONLY place advice is created."""
    _check_generation_cap(db)
    client = _find_client(body.client_id)

    content = generate_recommendation(client)
    
    record = Recommendation(
        client_id=client["id"],
        client_name=client["name"],
        risk_profile=client["risk_profile"],
        portfolio_value=client["portfolio_value"],
        investment_goal=client["investment_goal"],
        content=content,
        status=STATUS_DRAFT,
        model_name=MODEL_NAME,
    )

    _apply_rules(record)

    db.add(record)
    db.commit()
    db.refresh(record)

    return _payload(record, content)


@app.get("/recommendations/{rec_id}")
def read_recommendation(rec_id: int, db: Session = Depends(get_db)):
    return _get_record(db, rec_id).to_dict()


@app.post("/recommendations/{rec_id}/explain")
def explain(
    rec_id: int,
    refresh: bool = False,
    db: Session = Depends(get_db),
):
    """Explain the stored advice. Cached -- never re-derives the advice."""
    record = _get_record(db, rec_id)

    if record.explanation and not refresh:
        return record.to_dict()

    explanation = generate_explanation(
        record.client_snapshot(),
        record.content,
    )
    record.explanation = explanation
    record.explained_at = utcnow()

    db.commit()
    db.refresh(record)

    return _payload(record, explanation)


@app.post("/recommendations/{rec_id}/compliance")
def compliance(
    rec_id: int,
    refresh: bool = False,
    db: Session = Depends(get_db),
):
    """Compliance-review the stored advice, and timestamp that it happened."""
    record = _get_record(db, rec_id)

    if record.compliance_report and not refresh:
        return record.to_dict()

    compliance_report = check_compliance(
        record.client_snapshot(),
        record.content,
    )
    record.compliance_report = compliance_report
    record.compliance_checked_at = utcnow()

    db.commit()
    db.refresh(record)

    return _payload(record, compliance_report)


@app.post("/recommendations/{rec_id}/report")
def build_report(
    rec_id: int,
    refresh: bool = False,
    db: Session = Depends(get_db),
):
    """Produce the client-facing report from the stored advice."""
    record = _get_record(db, rec_id)

    if record.report and not refresh:
        return record.to_dict()

    report = generate_report(
        record.client_snapshot(),
        record.content,
    )
    record.report = report

    db.commit()
    db.refresh(record)

    return _payload(record, report)


@app.post("/recommendations/{rec_id}/rules")
def rerun_rules(rec_id: int, db: Session = Depends(get_db)):
    """Re-evaluate the deterministic rules against current POLICY.

    No model call, so this is free and instant. Useful after changing policy
    thresholds, and it makes the checks demonstrably reproducible.
    """
    record = _get_record(db, rec_id)

    _apply_rules(record)
    db.commit()
    db.refresh(record)

    return record.to_dict()


@app.post("/recommendations/{rec_id}/revise")
def revise(
    rec_id: int,
    body: ReviseRequest,
    db: Session = Depends(get_db),
):
    """Create a NEW record from advisor feedback; supersede the old one.

    The revision starts with no cached artefacts, which is the point: an
    explanation or compliance report written about the previous version must
    not carry over to text it no longer describes.
    """
    parent = _get_record(db, rec_id)

    if parent.status == STATUS_APPROVED:
        raise HTTPException(
            409,
            "Cannot revise an approved recommendation. Generate a new one instead.",
        )
    _check_generation_cap(db)

    revised_content = revise_recommendation(
        parent.client_snapshot(),
        parent.content,
        body.feedback,
    )

    child = Recommendation(
        client_id=parent.client_id,
        client_name=parent.client_name,
        risk_profile=parent.risk_profile,
        portfolio_value=parent.portfolio_value,
        investment_goal=parent.investment_goal,
        content=revised_content,
        status=STATUS_DRAFT,
        advisor_feedback=body.feedback,
        parent_id=parent.id,
        model_name=MODEL_NAME,
    )

    _apply_rules(child)

    parent.status = STATUS_SUPERSEDED
    parent.advisor_feedback = body.feedback

    db.add(child)
    db.commit()
    db.refresh(child)

    return _payload(child, revised_content)


@app.post("/recommendations/{rec_id}/approve")
def approve(
    rec_id: int,
    body: ApproveRequest,
    db: Session = Depends(get_db),
):
    """Sign off. Requires a report to exist, so approval is never abstract."""
    record = _get_record(db, rec_id)

    if record.status == STATUS_APPROVED:
        return record.to_dict()

    if record.status == STATUS_SUPERSEDED:
        raise HTTPException(409, "This version was superseded by a revision.")

    if not record.report:
        raise HTTPException(
            409,
            "Generate the client report before approving.",
        )

    # A deterministic rule failure blocks sign-off. It is overridable -- real
    # compliance always has an override path -- but only with a recorded
    # justification, which is the difference between a control and a warning.
    if record.rule_status == RULE_FAIL and not body.override_reason.strip():
        findings = record.rule_findings_dict() or {}
        failed = [
            f["detail"]
            for f in findings.get("findings", [])
            if f.get("status") == RULE_FAIL
        ]
        raise HTTPException(
            409,
            "Approval blocked by compliance rules. Provide an override "
            "justification to proceed. Failures: " + " | ".join(failed),
        )

    if body.override_reason.strip():
        record.override_reason = body.override_reason.strip()
        record.override_at = utcnow()

    record.status = STATUS_APPROVED
    record.approved_at = utcnow()
    if body.advisor_feedback:
        record.advisor_feedback = body.advisor_feedback

    db.commit()
    db.refresh(record)

    return record.to_dict()


@app.get("/recommendations/{rec_id}/report/pdf")
def download_pdf(rec_id: int, db: Session = Depends(get_db)):
    """Render the STORED report to PDF.

    Nothing is generated here. The bytes the client receives derive from the
    exact text the advisor read and approved -- which is the whole point of
    the refactor.
    """
    record = _get_record(db, rec_id)

    if record.status != STATUS_APPROVED:
        raise HTTPException(
            409,
            "Only approved recommendations can be exported to PDF.",
        )

    if not record.report:
        raise HTTPException(409, "No report stored for this recommendation.")

    pdf = create_pdf(record.report)

    safe_name = record.client_name.replace(" ", "_")
    filename = f"Wealth_Report_{safe_name}_{record.id}.pdf"

    return StreamingResponse(
        BytesIO(pdf),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# =====================================================================
# History
# =====================================================================

@app.get("/history")
def get_history(db: Session = Depends(get_db)):
    """Full audit trail, newest first."""
    records = (
        db.query(Recommendation)
        .order_by(Recommendation.created_at.desc())
        .all()
    )

    return [
        {
            "id": r.id,
            "client": r.client_name,
            "status": r.status,
            "feedback": r.advisor_feedback,
            "date": r.created_at.strftime("%Y-%m-%d %H:%M") if r.created_at else "",
            "recommendation": r.content,
            "parent_id": r.parent_id,
            "compliance_checked": r.compliance_checked_at is not None,
            "rule_status": r.rule_status,
            "overridden": bool(r.override_reason),
            "override_reason": r.override_reason,
            "model_name": r.model_name,
        }
        for r in records
    ]