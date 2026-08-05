"""End-to-end flow test with the LLM stubbed out.

The stubs return a different string on every call, deliberately. That is what
makes this test meaningful: if any endpoint still re-derives the advice
instead of reading the stored row, the artefacts will reference a different
version and the assertions will fail.

Run:  python -m pytest backend/test_flow.py -v      (from the project root)
"""

import itertools
import os

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# --- Counters proving each generator is called at most once per record ----
_counters = {
    "recommendation": itertools.count(1),
    "explanation": itertools.count(1),
    "compliance": itertools.count(1),
    "report": itertools.count(1),
    "revision": itertools.count(1),
}
call_log: list[str] = []


@pytest.fixture()
def client(monkeypatch):
    """App wired to a throwaway in-memory DB with all LLM calls stubbed.

    In-memory rather than a temp file, deliberately. A file-backed test DB has
    to be unlinked during teardown, and Windows refuses to delete a file the
    SQLAlchemy connection pool still holds open (WinError 32). `:memory:`
    disappears with the connection, so there is nothing to clean up and the
    fixture behaves identically on Windows, macOS and Linux.

    StaticPool is required: by default SQLAlchemy opens a new connection per
    checkout, and every new connection to `:memory:` gets its OWN empty
    database. StaticPool reuses a single connection, so the schema and rows
    persist across requests within one test.
    """
    import backend.database as database

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", TestingSession)

    import backend.main as main

    database.Base.metadata.create_all(bind=engine)

    def _db_override():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    # Each stub returns a UNIQUE string, so cross-contamination is detectable.
    def fake_recommendation(client_data):
        call_log.append("recommendation")
        return f"REC-v{next(_counters['recommendation'])} for {client_data['name']}"

    def fake_explanation(client_data, recommendation):
        call_log.append("explanation")
        return f"EXPLAIN-v{next(_counters['explanation'])} of [{recommendation}]"

    def fake_compliance(client_data, recommendation):
        call_log.append("compliance")
        return f"COMPLIANCE-v{next(_counters['compliance'])} of [{recommendation}]"

    def fake_report(client_data, recommendation):
        call_log.append("report")
        return f"REPORT-v{next(_counters['report'])} of [{recommendation}]"

    def fake_revision(client_data, old, feedback):
        call_log.append("revision")
        return f"REC-revised-v{next(_counters['revision'])} [{feedback}]"

    monkeypatch.setattr(main, "generate_recommendation", fake_recommendation)
    monkeypatch.setattr(main, "generate_explanation", fake_explanation)
    monkeypatch.setattr(main, "check_compliance", fake_compliance)
    monkeypatch.setattr(main, "generate_report", fake_report)
    monkeypatch.setattr(main, "revise_recommendation", fake_revision)

    main.app.dependency_overrides[main.get_db] = _db_override

    call_log.clear()
    with TestClient(main.app) as c:
        yield c

    main.app.dependency_overrides.clear()
    engine.dispose()


# =====================================================================
# The regression this refactor exists to prevent
# =====================================================================

def test_all_artefacts_describe_the_same_advice(client):
    """Explanation, compliance and report must all cite the SAME advice."""
    created = client.post("/recommendations", json={"client_id": 1}).json()
    rec_id = created["id"]
    advice = created["recommendation"]

    explained = client.post(f"/recommendations/{rec_id}/explain").json()
    checked = client.post(f"/recommendations/{rec_id}/compliance").json()
    reported = client.post(f"/recommendations/{rec_id}/report").json()

    assert advice in explained["explanation"]
    assert advice in checked["compliance_report"]
    assert advice in reported["report"]

    # And the advice itself never changed along the way.
    assert explained["recommendation"] == advice
    assert checked["recommendation"] == advice
    assert reported["recommendation"] == advice

    # Exactly one advice generation for the whole session.
    assert call_log.count("recommendation") == 1


def test_pdf_matches_the_approved_report(client):
    """The PDF must contain the stored report, not a freshly generated one."""
    created = client.post("/recommendations", json={"client_id": 2}).json()
    rec_id = created["id"]

    report = client.post(f"/recommendations/{rec_id}/report").json()["report"]
    client.post(f"/recommendations/{rec_id}/approve", json={})

    pdf = client.get(f"/recommendations/{rec_id}/report/pdf")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content[:4] == b"%PDF"

    # No generator ran during PDF export.
    before = len(call_log)
    client.get(f"/recommendations/{rec_id}/report/pdf")
    assert len(call_log) == before

    stored = client.get(f"/recommendations/{rec_id}").json()
    assert stored["report"] == report


def test_artefacts_are_cached_not_regenerated(client):
    """Re-clicking a button must not spend a second LLM call."""
    rec_id = client.post("/recommendations", json={"client_id": 1}).json()["id"]

    first = client.post(f"/recommendations/{rec_id}/explain").json()["explanation"]
    calls_after_first = call_log.count("explanation")

    second = client.post(f"/recommendations/{rec_id}/explain").json()["explanation"]

    assert first == second
    assert call_log.count("explanation") == calls_after_first == 1

    # ...unless refresh is explicitly requested.
    third = client.post(
        f"/recommendations/{rec_id}/explain", params={"refresh": True}
    ).json()["explanation"]
    assert third != first
    assert call_log.count("explanation") == 2


# =====================================================================
# Revision lineage
# =====================================================================

def test_revision_creates_new_record_and_supersedes_parent(client):
    parent = client.post("/recommendations", json={"client_id": 1}).json()
    parent_id = parent["id"]

    client.post(f"/recommendations/{parent_id}/explain")

    child = client.post(
        f"/recommendations/{parent_id}/revise",
        json={"feedback": "Reduce equity to 50%"},
    ).json()

    assert child["id"] != parent_id
    assert child["parent_id"] == parent_id
    assert child["status"] == "draft"
    assert "Reduce equity to 50%" in child["recommendation"]

    # Stale artefacts must NOT carry over to text they no longer describe.
    assert child["explanation"] is None
    assert child["compliance_report"] is None
    assert child["report"] is None

    # Parent is preserved, not overwritten -- audit trail intact.
    old = client.get(f"/recommendations/{parent_id}").json()
    assert old["status"] == "superseded"
    assert old["recommendation"] == parent["recommendation"]


def test_revised_advice_reaches_the_pdf(client):
    """The original bug: advisor feedback never made it into the deliverable."""
    parent_id = client.post("/recommendations", json={"client_id": 1}).json()["id"]
    client.post(f"/recommendations/{parent_id}/report")

    child = client.post(
        f"/recommendations/{parent_id}/revise",
        json={"feedback": "More bonds"},
    ).json()
    child_id = child["id"]

    report = client.post(f"/recommendations/{child_id}/report").json()["report"]
    assert child["recommendation"] in report
    assert "More bonds" in report

    client.post(f"/recommendations/{child_id}/approve", json={})
    assert client.get(f"/recommendations/{child_id}/report/pdf").status_code == 200


# =====================================================================
# Gate enforcement
# =====================================================================

def test_cannot_approve_without_report(client):
    rec_id = client.post("/recommendations", json={"client_id": 1}).json()["id"]
    resp = client.post(f"/recommendations/{rec_id}/approve", json={})
    assert resp.status_code == 409


def test_cannot_export_pdf_before_approval(client):
    rec_id = client.post("/recommendations", json={"client_id": 1}).json()["id"]
    client.post(f"/recommendations/{rec_id}/report")
    assert client.get(f"/recommendations/{rec_id}/report/pdf").status_code == 409


def test_cannot_revise_after_approval(client):
    rec_id = client.post("/recommendations", json={"client_id": 1}).json()["id"]
    client.post(f"/recommendations/{rec_id}/report")
    client.post(f"/recommendations/{rec_id}/approve", json={})

    resp = client.post(
        f"/recommendations/{rec_id}/revise", json={"feedback": "change it"}
    )
    assert resp.status_code == 409


def test_compliance_check_is_timestamped(client):
    rec_id = client.post("/recommendations", json={"client_id": 1}).json()["id"]

    assert client.get(f"/recommendations/{rec_id}").json()["compliance_checked_at"] is None

    client.post(f"/recommendations/{rec_id}/compliance")
    assert client.get(f"/recommendations/{rec_id}").json()["compliance_checked_at"]


# =====================================================================
# Error handling (previously returned HTTP 200 with an error body)
# =====================================================================

def test_missing_client_returns_404(client):
    resp = client.post("/recommendations", json={"client_id": 999})
    assert resp.status_code == 404
    assert "detail" in resp.json()


def test_missing_recommendation_returns_404(client):
    assert client.get("/recommendations/9999").status_code == 404
    assert client.post("/recommendations/9999/explain").status_code == 404


def test_malformed_body_returns_422(client):
    assert client.post("/recommendations", json={}).status_code == 422
    rec_id = client.post("/recommendations", json={"client_id": 1}).json()["id"]
    assert client.post(f"/recommendations/{rec_id}/revise", json={}).status_code == 422


def test_history_includes_lineage(client):
    parent_id = client.post("/recommendations", json={"client_id": 1}).json()["id"]
    client.post(
        f"/recommendations/{parent_id}/revise", json={"feedback": "tweak"}
    )

    history = client.get("/history").json()
    assert len(history) == 2
    assert any(h["parent_id"] == parent_id for h in history)


# =====================================================================
# Provider failures reach the advisor as actionable HTTP codes (Task 3)
# =====================================================================

def test_transient_provider_failure_returns_503(client, monkeypatch):
    """Rate limits must not surface as an opaque 500."""
    import backend.main as main
    from backend.llm import LLMUnavailableError

    def unavailable(client_data):
        raise LLMUnavailableError("Rate limited. Please try again in a moment.")

    monkeypatch.setattr(main, "generate_recommendation", unavailable)

    resp = client.post("/recommendations", json={"client_id": 1})

    assert resp.status_code == 503
    assert "try again" in resp.json()["detail"].lower()


def test_misconfiguration_returns_500_with_guidance(client, monkeypatch):
    import backend.main as main
    from backend.llm import LLMConfigError

    def misconfigured(client_data):
        raise LLMConfigError("GEMINI_API_KEY is not set.")

    monkeypatch.setattr(main, "generate_recommendation", misconfigured)

    resp = client.post("/recommendations", json={"client_id": 1})

    assert resp.status_code == 500
    assert "configuration" in resp.json()["detail"].lower()


def test_failed_generation_persists_nothing(client, monkeypatch):
    """A failed call must not leave a half-written record in the audit trail."""
    import backend.main as main
    from backend.llm import LLMUnavailableError

    monkeypatch.setattr(
        main,
        "generate_recommendation",
        lambda c: (_ for _ in ()).throw(LLMUnavailableError("down")),
    )

    client.post("/recommendations", json={"client_id": 1})

    assert client.get("/history").json() == []


def test_failed_explain_leaves_the_advice_intact(client, monkeypatch):
    """If explaining fails, the recommendation itself must survive."""
    import backend.main as main
    from backend.llm import LLMUnavailableError

    created = client.post("/recommendations", json={"client_id": 1}).json()
    rec_id = created["id"]

    monkeypatch.setattr(
        main,
        "generate_explanation",
        lambda c, r: (_ for _ in ()).throw(LLMUnavailableError("down")),
    )

    assert client.post(f"/recommendations/{rec_id}/explain").status_code == 503

    record = client.get(f"/recommendations/{rec_id}").json()
    assert record["recommendation"] == created["recommendation"]
    assert record["explanation"] is None


def test_retry_count_is_reported_when_a_retry_happened(client, monkeypatch):
    """The UI can tell the advisor a retry occurred."""
    import backend.main as main
    from backend.llm import GeneratedText

    monkeypatch.setattr(
        main,
        "generate_recommendation",
        lambda c: GeneratedText("advice after a retry", attempts=2),
    )

    payload = client.post("/recommendations", json={"client_id": 1}).json()
    assert payload["generation_attempts"] == 2


def test_no_retry_field_on_a_clean_first_attempt(client):
    payload = client.post("/recommendations", json={"client_id": 1}).json()
    assert "generation_attempts" not in payload


def test_health_reports_config_without_leaking_the_key(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "provider" in body["llm"]
    assert "model" in body["llm"]
    assert isinstance(body["llm"]["api_key_configured"], bool)
    assert "test-key-not-used" not in str(body)


# =====================================================================
# Deterministic compliance gate (Task 8)
# =====================================================================

BREACHING_ALLOCATION = """## Suggested Asset Allocation

- Growth Equities: 92%
- Cash: 8%
"""

CLEAN_ALLOCATION = """## Suggested Asset Allocation

- Equities: 55%
- Fixed Income: 35%
- Cash & Equivalents: 10%
"""


def make_record(client, monkeypatch, advice, client_id=1):
    """Create a recommendation whose text is exactly `advice`."""
    import backend.main as main

    monkeypatch.setattr(main, "generate_recommendation", lambda c: advice)
    created = client.post("/recommendations", json={"client_id": client_id}).json()
    client.post(f"/recommendations/{created['id']}/report")
    return created


def test_rules_run_automatically_at_generation(client, monkeypatch):
    """No extra click required -- the checks are free, so they always run."""
    created = make_record(client, monkeypatch, CLEAN_ALLOCATION)

    assert created["rule_status"] == "pass"
    assert created["rule_findings"]["allocation"]["total"] == 100.0


def test_breaching_allocation_is_flagged_fail(client, monkeypatch):
    created = make_record(client, monkeypatch, BREACHING_ALLOCATION)

    assert created["rule_status"] == "fail"
    details = [f["detail"] for f in created["rule_findings"]["findings"]]
    assert any("92" in d for d in details)


def test_rule_failure_blocks_approval(client, monkeypatch):
    """The gate that turns a warning into a control."""
    created = make_record(client, monkeypatch, BREACHING_ALLOCATION)

    resp = client.post(f"/recommendations/{created['id']}/approve", json={})

    assert resp.status_code == 409
    assert "blocked by compliance rules" in resp.json()["detail"].lower()

    # And it really is not approved.
    assert client.get(f"/recommendations/{created['id']}").json()["status"] == "draft"


def test_override_requires_a_non_empty_justification(client, monkeypatch):
    created = make_record(client, monkeypatch, BREACHING_ALLOCATION)

    resp = client.post(
        f"/recommendations/{created['id']}/approve",
        json={"override_reason": "   "},
    )
    assert resp.status_code == 409


def test_documented_override_unblocks_and_is_recorded(client, monkeypatch):
    created = make_record(client, monkeypatch, BREACHING_ALLOCATION)
    reason = "Client signed a professional-investor declaration on 2026-07-30."

    approved = client.post(
        f"/recommendations/{created['id']}/approve",
        json={"override_reason": reason},
    ).json()

    assert approved["status"] == "approved"
    assert approved["override_reason"] == reason
    assert approved["override_at"] is not None

    # The override survives into the audit trail.
    entry = next(h for h in client.get("/history").json() if h["id"] == created["id"])
    assert entry["overridden"] is True
    assert entry["override_reason"] == reason


def test_clean_allocation_approves_without_override(client, monkeypatch):
    created = make_record(client, monkeypatch, CLEAN_ALLOCATION)

    approved = client.post(
        f"/recommendations/{created['id']}/approve", json={}
    ).json()

    assert approved["status"] == "approved"
    assert approved["override_reason"] is None
    assert approved["override_at"] is None


def test_unparseable_allocation_warns_and_does_not_block(client, monkeypatch):
    """A formatting problem must not stop an advisor from working."""
    created = make_record(client, monkeypatch, "A balanced approach is advised.")

    assert created["rule_status"] == "warn"
    resp = client.post(f"/recommendations/{created['id']}/approve", json={})
    assert resp.status_code == 200


def test_revision_is_re_checked_not_inherited(client, monkeypatch):
    """A revision that fixes a breach must clear, and vice versa."""
    import backend.main as main

    created = make_record(client, monkeypatch, BREACHING_ALLOCATION)
    assert created["rule_status"] == "fail"

    monkeypatch.setattr(main, "revise_recommendation", lambda c, o, f: CLEAN_ALLOCATION)
    child = client.post(
        f"/recommendations/{created['id']}/revise",
        json={"feedback": "Reduce equity to 55%"},
    ).json()

    assert child["rule_status"] == "pass"
    assert child["id"] != created["id"]

    # The parent's failing finding is preserved, not rewritten.
    parent = client.get(f"/recommendations/{created['id']}").json()
    assert parent["rule_status"] == "fail"


def test_rules_can_be_recomputed_without_a_model_call(client, monkeypatch):
    """Reproducibility: re-running the checks yields the identical result."""
    created = make_record(client, monkeypatch, BREACHING_ALLOCATION)
    before = len(call_log)

    rerun = client.post(f"/recommendations/{created['id']}/rules").json()

    assert len(call_log) == before, "recomputing rules must not call the model"
    assert rerun["rule_status"] == created["rule_status"]
    assert rerun["rule_findings"] == created["rule_findings"]


def test_findings_store_the_policy_that_produced_them(client, monkeypatch):
    """An old finding stays interpretable after thresholds change."""
    created = make_record(client, monkeypatch, CLEAN_ALLOCATION)

    policy = created["rule_findings"]["policy"]
    assert "equity_bands" in policy
    assert "max_single_class_pct" in policy
    
# =====================================================================
# Daily generation cap
# =====================================================================
# The cap exists because a public URL with no limit lets one visitor exhaust
# the day's free-tier quota. It bounds ROW creation, not model calls: every
# artefact after generation is cached against an existing row, so rows bound
# total spend. Both row-creating endpoints generate, so both must be capped.
#
# DAILY_GENERATION_CAP is read from the environment at import time, so these
# patch the module attribute rather than the environment.

def test_cap_blocks_a_second_generation(client, monkeypatch):
    import backend.main as main

    monkeypatch.setattr(main, "DAILY_GENERATION_CAP", 1)

    assert client.post("/recommendations", json={"client_id": 1}).status_code == 201

    second = client.post("/recommendations", json={"client_id": 1})
    assert second.status_code == 429
    assert "limit" in second.json()["detail"].lower()


def test_cap_also_blocks_revision(client, monkeypatch):
    """A revision generates too. Capping only /recommendations would leave
    the cheaper-looking endpoint as an uncapped way to spend quota."""
    import backend.main as main

    rec_id = client.post("/recommendations", json={"client_id": 1}).json()["id"]

    monkeypatch.setattr(main, "DAILY_GENERATION_CAP", 1)

    blocked = client.post(
        f"/recommendations/{rec_id}/revise", json={"feedback": "more bonds"}
    )
    assert blocked.status_code == 429


def test_cap_of_zero_disables_the_limit(client, monkeypatch):
    """The default. Local development must be unaffected."""
    import backend.main as main

    monkeypatch.setattr(main, "DAILY_GENERATION_CAP", 0)

    for _ in range(5):
        assert client.post("/recommendations", json={"client_id": 1}).status_code == 201


def test_cap_ignores_rows_older_than_the_window(client, monkeypatch):
    """Rolling 24h, so yesterday's demo does not consume today's budget."""
    import backend.main as main
    from datetime import timedelta

    from backend.models import Recommendation, utcnow

    rec_id = client.post("/recommendations", json={"client_id": 1}).json()["id"]

    # Age the existing row out of the window.
    db = next(main.app.dependency_overrides[main.get_db]())
    record = db.query(Recommendation).filter(Recommendation.id == rec_id).one()
    record.created_at = utcnow() - timedelta(hours=25)
    db.commit()

    monkeypatch.setattr(main, "DAILY_GENERATION_CAP", 1)

    assert client.post("/recommendations", json={"client_id": 1}).status_code == 201


def test_cap_does_not_mask_a_gate_violation(client, monkeypatch):
    """An approved record must still report 409, not 429.

    The cap is checked AFTER the 404/409 gates deliberately: a request that
    was going to be rejected anyway must not consume budget, and the advisor
    needs the real reason.
    """
    import backend.main as main

    rec_id = client.post("/recommendations", json={"client_id": 1}).json()["id"]
    client.post(f"/recommendations/{rec_id}/report")
    client.post(f"/recommendations/{rec_id}/approve", json={})

    monkeypatch.setattr(main, "DAILY_GENERATION_CAP", 1)

    blocked = client.post(
        f"/recommendations/{rec_id}/revise", json={"feedback": "change it"}
    )
    assert blocked.status_code == 409