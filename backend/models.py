"""Database models for the Wealth Advisor Copilot.

Design note
-----------
A recommendation is an *audit record*, not a scratch value. Once created it
is persisted immediately, and every derived artefact (explanation, compliance
report, client report) is stored against that same row. This is what
guarantees the document an advisor approves is the document the client
receives -- the artefacts cannot drift from the advice they describe,
because they are columns on the same record.

Revisions never overwrite. A revision creates a new row pointing back at its
parent via `parent_id`, and the parent is marked `superseded`. The full
lineage of what was advised, when, and on whose feedback stays intact.

Typing note
-----------
Columns use SQLAlchemy 2.0 `Mapped[...]` / `mapped_column()` rather than the
older bare `Column(...)`. Functionally identical, but it tells type checkers
that `record.content` is a `str` rather than a `Column[str]`. With the old
style, every `record.explanation = "text"` assignment was reported as a type
error by Pylance -- 20 false positives that buried real ones.

`Mapped[str]` implies NOT NULL; `Mapped[str | None]` implies nullable.
"""

import json
from datetime import datetime, timezone

from sqlalchemy import ForeignKey, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.database import Base


def utcnow() -> datetime:
    """Timezone-aware UTC timestamp.

    `datetime.utcnow` is deprecated from Python 3.12 and returns a naive
    datetime, which silently misbehaves once anything crosses a timezone.
    """
    return datetime.now(timezone.utc)


# Lifecycle states for a recommendation record.
STATUS_DRAFT = "draft"
STATUS_APPROVED = "approved"
STATUS_SUPERSEDED = "superseded"


class Recommendation(Base):
    """A single generated recommendation and everything derived from it."""

    __tablename__ = "recommendations"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)

    # ---- Client profile snapshot -----------------------------------
    # Deliberately denormalised. An audit record must reflect the profile
    # as it stood when the advice was given; if the client's risk profile
    # is later changed, historic records must not silently change with it.
    client_id: Mapped[int] = mapped_column(index=True)
    client_name: Mapped[str]
    risk_profile: Mapped[str]
    portfolio_value: Mapped[int]
    investment_goal: Mapped[str]

    # ---- The advice ------------------------------------------------
    content: Mapped[str] = mapped_column(Text)

    # ---- Derived artefacts (cached; always match `content`) --------
    explanation: Mapped[str | None] = mapped_column(Text, default=None)
    compliance_report: Mapped[str | None] = mapped_column(Text, default=None)
    report: Mapped[str | None] = mapped_column(Text, default=None)

    # ---- Deterministic rule check ----------------------------------
    # Computed by compliance_rules.evaluate() at generation time. Stored
    # separately from `compliance_report` because they are different kinds of
    # claim: this one is arithmetic and reproducible, that one is the model's
    # judgement. Conflating them would hide which is which.
    rule_status: Mapped[str | None] = mapped_column(default=None, index=True)
    rule_findings: Mapped[str | None] = mapped_column(Text, default=None)

    # ---- Documented override ---------------------------------------
    # A FAIL blocks approval unless the advisor records a justification. The
    # override is retained on the record, because "who overrode what, and why"
    # is exactly what an audit needs to be able to answer.
    override_reason: Mapped[str | None] = mapped_column(Text, default=None)
    override_at: Mapped[datetime | None] = mapped_column(default=None)

    # ---- Lifecycle -------------------------------------------------
    status: Mapped[str] = mapped_column(default=STATUS_DRAFT, index=True)
    advisor_feedback: Mapped[str | None] = mapped_column(Text, default=None)
    parent_id: Mapped[int | None] = mapped_column(
        ForeignKey("recommendations.id"),
        default=None,
    )

    # ---- Audit trail -----------------------------------------------
    model_name: Mapped[str | None] = mapped_column(default=None)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)
    explained_at: Mapped[datetime | None] = mapped_column(default=None)
    compliance_checked_at: Mapped[datetime | None] = mapped_column(default=None)
    approved_at: Mapped[datetime | None] = mapped_column(default=None)

    # ---- Serialisation ---------------------------------------------
    def client_snapshot(self) -> dict:
        """Rebuild the client dict the prompt builders expect.

        Generators are fed *this*, not the live `sample_data` entry, so a
        regenerated artefact always describes the same profile the original
        advice was based on.
        """
        return {
            "id": self.client_id,
            "name": self.client_name,
            "risk_profile": self.risk_profile,
            "portfolio_value": self.portfolio_value,
            "investment_goal": self.investment_goal,
        }

    def rule_findings_dict(self) -> dict | None:
        """Decode the stored rule evaluation, tolerating malformed JSON."""
        if not self.rule_findings:
            return None
        try:
            return json.loads(self.rule_findings)
        except (ValueError, TypeError):
            return None

    def to_dict(self) -> dict:
        def ts(value: datetime | None) -> str | None:
            return value.isoformat() if value else None

        return {
            "id": self.id,
            "client": self.client_snapshot(),
            "recommendation": self.content,
            "explanation": self.explanation,
            "compliance_report": self.compliance_report,
            "report": self.report,
            "status": self.status,
            "rule_status": self.rule_status,
            "rule_findings": self.rule_findings_dict(),
            "override_reason": self.override_reason,
            "override_at": ts(self.override_at),
            "advisor_feedback": self.advisor_feedback,
            "parent_id": self.parent_id,
            "model_name": self.model_name,
            "created_at": ts(self.created_at),
            "updated_at": ts(self.updated_at),
            "explained_at": ts(self.explained_at),
            "compliance_checked_at": ts(self.compliance_checked_at),
            "approved_at": ts(self.approved_at),
        }