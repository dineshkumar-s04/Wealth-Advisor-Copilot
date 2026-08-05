"""Wealth Advisor Copilot -- advisor dashboard.

State model
-----------
The single source of truth is the server-side recommendation record. This UI
holds one thing in session state: `record`, the last dict the API returned.
Every action posts, then replaces `record` wholesale with the response.

That is why the explanation and compliance report no longer vanish when
another button is clicked. Previously they were rendered inside the
`if st.button(...)` branch that produced them, so Streamlit's top-to-bottom
rerun discarded them on the next interaction. Now they are persisted fields
on the record and are re-rendered from it on every pass.
"""

import hmac
import os
from typing import Any

import requests
import streamlit as st

# Overridable so the container can point elsewhere. The default keeps
# `streamlit run frontend/app.py` working exactly as before.
API = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
TIMEOUT = 120  # LLM calls are slow; generous but bounded.

st.set_page_config(page_title="Wealth Advisor Copilot", layout="wide")


def _require_password() -> None:
    """Single shared password in front of the whole UI.

    This is a demo gate, not authentication. There are no accounts, no
    lockout, and no per-advisor attribution -- the audit trail records that
    *an* advisor approved, not which one. The README's "no authentication"
    limitation still stands; this only stops a stranger who finds the URL
    from spending the API quota or reading client reports.

    Skipped entirely when APP_PASSWORD is unset, so local development is
    unaffected.
    """
    expected = os.getenv("APP_PASSWORD")
    if not expected or st.session_state.get("authenticated"):
        return

    st.title("💼 Wealth Advisor Copilot")
    st.caption("Enter the access password to continue.")
    entered = st.text_input("Password", type="password")

    if entered:
        # compare_digest, not ==, so the response time does not leak how many
        # leading characters were correct.
        if hmac.compare_digest(entered, expected):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")

    # Halts the script here. Without this, everything below still renders.
    st.stop()


_require_password()

st.title("💼 Wealth Advisor Copilot")
st.caption("AI-assisted recommendations with advisor sign-off and an audit trail")


# =====================================================================
# API helper
# =====================================================================

def api(method: str, path: str, **kwargs) -> tuple[bool, Any]:
    """Call the backend. Returns (ok, response_or_error_message).

    The return is annotated `tuple[bool, Any]` deliberately. Without it, a
    type checker infers the union `tuple[bool, Response] | tuple[bool, str]`
    and then flags every `record["key"]` downstream as subscripting a `str`
    -- 66 false positives from one unannotated signature. `Any` is the honest
    type at a JSON boundary: the shape is validated by the server, not here.
    """
    try:
        resp = requests.request(
            method, f"{API}{path}", timeout=TIMEOUT, **kwargs
        )
    except requests.exceptions.ConnectionError:
        return False, "Cannot reach the backend. Is uvicorn running?"
    except requests.exceptions.Timeout:
        return False, "The request timed out. The model may be overloaded."

    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        if isinstance(detail, list):  # FastAPI validation errors
            detail = "; ".join(str(d.get("msg", d)) for d in detail)

        # 503 means the model provider was transiently unavailable and the
        # server already retried. Phrase it as an action, not a stack trace.
        if resp.status_code == 503:
            return False, f"{detail} (You can retry the same step.)"

        return False, f"{resp.status_code}: {detail}"

    return True, resp


def api_json(method: str, path: str, **kwargs) -> tuple[bool, Any]:
    """Same as `api`, but returns the decoded JSON body on success."""
    ok, result = api(method, path, **kwargs)
    return (True, result.json()) if ok else (False, result)


# =====================================================================
# Session state
# =====================================================================

st.session_state.setdefault("record", None)
st.session_state.setdefault("selected_client_id", None)
st.session_state.setdefault("error", None)
st.session_state.setdefault("retry_notice", None)


def set_record(record: dict):
    st.session_state.record = record
    st.session_state.error = None

    # Transient response metadata, not part of the record. Surfaced so a
    # silent server-side retry is still visible to the advisor.
    attempts = record.get("generation_attempts")
    st.session_state.retry_notice = (
        f"The provider was briefly unavailable; succeeded on attempt {attempts}."
        if attempts
        else None
    )


def run_action(label: str, method: str, path: str, **kwargs):
    """Execute an API action inside a spinner and refresh the record."""
    with st.spinner(label):
        ok, payload = api_json(method, path, **kwargs)
    if ok:
        set_record(payload)
    else:
        st.session_state.error = payload
    st.rerun()


# =====================================================================
# Client selection
# =====================================================================

ok, clients = api_json("GET", "/clients")

if not ok:
    st.error(f"⚠️ {clients}")
    st.stop()

names = [c["name"] for c in clients]
selected_name = st.selectbox("Select Client", names)
client = next(c for c in clients if c["name"] == selected_name)

if st.session_state.selected_client_id != client["id"]:
    st.session_state.selected_client_id = client["id"]
    st.session_state.record = None
    st.session_state.error = None

col_a, col_b, col_c = st.columns(3)
col_a.metric("Risk Profile", client["risk_profile"])
col_b.metric("Portfolio Value", f"${client['portfolio_value']:,}")
col_c.metric("Investment Goal", client["investment_goal"])

st.divider()

if st.session_state.error:
    st.error(f"⚠️ {st.session_state.error}")

if st.session_state.retry_notice:
    st.info(f"🔁 {st.session_state.retry_notice}")

record = st.session_state.record

# =====================================================================
# Generate
# =====================================================================

if record is None:
    if st.button("🤖 Generate Recommendation", use_container_width=True, type="primary"):
        run_action(
            "Generating recommendation...",
            "POST",
            "/recommendations",
            json={"client_id": client["id"]},
        )
    st.stop()


rec_id = record["id"]
status = record["status"]

STATUS_STYLE = {
    "draft": ("🟡", "Draft — awaiting advisor review"),
    "approved": ("🟢", "Approved — cleared for client delivery"),
    "superseded": ("⚪", "Superseded by a revision"),
}
icon, status_text = STATUS_STYLE.get(status, ("•", status))

st.subheader(f"{icon} Recommendation #{rec_id}")
st.caption(
    f"{status_text}  ·  model `{record['model_name']}`  ·  created {record['created_at'][:16]}"
)

if record["parent_id"]:
    st.info(f"↩️ Revision of recommendation #{record['parent_id']}")

st.markdown(record["recommendation"])

st.divider()

# =====================================================================
# Deterministic compliance rules
# =====================================================================
# Distinct from the model's compliance narrative below, and labelled as such.
# These are arithmetic checks against firm policy: reproducible, and the only
# claim in this app that does not depend on the model.

RULE_BADGE = {"pass": "✅", "warn": "⚠️", "fail": "⛔"}
RULE_HEADLINE = {
    "pass": ("success", "All policy rules passed"),
    "warn": ("warning", "Policy rules passed with warnings"),
    "fail": ("error", "Policy rules FAILED — sign-off is blocked"),
}

rule_status = record.get("rule_status")
rule_findings = record.get("rule_findings") or {}

if rule_status:
    kind, headline = RULE_HEADLINE.get(rule_status, ("info", rule_status))
    getattr(st, kind)(f"{RULE_BADGE.get(rule_status, '•')} **{headline}**")

    with st.expander("📐 Policy Rule Checks (deterministic)", expanded=rule_status != "pass"):
        st.caption(
            "Evaluated arithmetically in Python against firm policy — not by "
            "the language model. Same input always produces the same result."
        )

        for item in rule_findings.get("findings", []):
            badge = RULE_BADGE.get(item["status"], "•")
            st.markdown(f"{badge} **{item['title']}** — {item['detail']}")

        parsed = rule_findings.get("allocation", {})
        if parsed.get("parsed"):
            st.caption("Parsed allocation by policy category:")
            st.table(
                [
                    {"Category": name.replace("_", " ").title(), "Weight": f"{pct:g}%"}
                    for name, pct in parsed.get("by_category", {}).items()
                ]
            )
            st.caption(f"Total: {parsed.get('total', 0):g}%")
        else:
            st.caption(
                "No machine-readable allocation was found, so the arithmetic "
                "checks could not run. Review the allocation manually."
            )

    st.divider()

# =====================================================================
# Analysis actions
# =====================================================================

left, right = st.columns(2)

with left:
    if st.button("🔍 Explain Recommendation", use_container_width=True):
        run_action(
            "Generating explanation...", "POST", f"/recommendations/{rec_id}/explain"
        )

with right:
    if st.button("🛡 Run Compliance Check", use_container_width=True):
        run_action(
            "Running compliance check...", "POST", f"/recommendations/{rec_id}/compliance"
        )

# Rendered from the record, so they survive every rerun.
if record["explanation"]:
    with st.expander("📘 Explainability", expanded=True):
        st.markdown(record["explanation"])

if record["compliance_report"]:
    with st.expander("🛡 Compliance Report", expanded=True):
        st.markdown(record["compliance_report"])
        if record["compliance_checked_at"]:
            st.caption(f"Checked at {record['compliance_checked_at'][:19]} UTC")

st.divider()

# =====================================================================
# Client report
# =====================================================================

if not record["report"]:
    if st.button("📄 Generate Client Report", use_container_width=True):
        run_action("Generating client report...", "POST", f"/recommendations/{rec_id}/report")
else:
    st.subheader("📄 Client Report")
    st.text_area(
        "Generated Report", value=record["report"], height=420, disabled=True
    )

    st.divider()
    st.subheader("👨‍💼 Advisor Review")

    if not record["compliance_checked_at"]:
        st.warning("⚠️ No compliance check has been run on this version yet.")

    if status == "draft":
        blocked = record.get("rule_status") == "fail"

        if blocked:
            # Not a dead end: the override path is always available, but it
            # requires a recorded justification. That is the difference between
            # a compliance control and a louder warning.
            st.error(
                "⛔ **Sign-off blocked by policy rules.** Either request a "
                "revision, or record a written justification to override."
            )

        approve_col, revise_col = st.columns(2)

        with approve_col:
            if blocked:
                with st.form("override_form"):
                    st.markdown("**Override with justification**")
                    justification = st.text_area(
                        "Why is this recommendation suitable despite the rule failure?",
                        placeholder=(
                            "Example: Client holds a separate cash reserve of "
                            "$80,000 and signed a professional-investor "
                            "declaration on 2026-07-30."
                        ),
                        height=110,
                    )
                    st.caption(
                        "This text is stored permanently on the audit record "
                        "and shown in the trail below."
                    )
                    if st.form_submit_button(
                        "⚠️ Override & Approve", use_container_width=True
                    ):
                        if not justification.strip():
                            st.session_state.error = (
                                "An override requires a written justification."
                            )
                            st.rerun()
                        run_action(
                            "Recording override and approval...",
                            "POST",
                            f"/recommendations/{rec_id}/approve",
                            json={"override_reason": justification},
                        )
            else:
                if st.button("✅ Approve", use_container_width=True, type="primary"):
                    run_action(
                        "Recording approval...",
                        "POST",
                        f"/recommendations/{rec_id}/approve",
                        json={},
                    )

        with revise_col:
            with st.form("revise_form"):
                feedback = st.text_area(
                    "Advisor Feedback",
                    placeholder="Example: Reduce equity exposure to 50% and increase bonds.",
                )
                if st.form_submit_button("✏️ Request Revision", use_container_width=True):
                    if not feedback.strip():
                        st.session_state.error = "Enter feedback before requesting a revision."
                        st.rerun()
                    run_action(
                        "Applying advisor feedback...",
                        "POST",
                        f"/recommendations/{rec_id}/revise",
                        json={"feedback": feedback},
                    )

    elif status == "approved":
        st.success(
            f"✅ Approved at {record['approved_at'][:19]} UTC — cleared for delivery."
        )

        if record.get("override_reason"):
            st.warning(
                f"⚠️ **Approved via documented override** at "
                f"{record['override_at'][:19]} UTC\n\n"
                f"_{record['override_reason']}_"
            )

        ok, pdf = api("GET", f"/recommendations/{rec_id}/report/pdf")
        if ok:
            st.download_button(
                "⬇ Download Approved PDF",
                data=pdf.content,
                file_name=f"Wealth_Report_{client['name'].replace(' ', '_')}_{rec_id}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
            st.caption(
                "This PDF is rendered from the stored, approved report — "
                "not regenerated."
            )
        else:
            st.error(f"⚠️ {pdf}")

    if st.button("🔄 Start a new recommendation for this client"):
        st.session_state.record = None
        st.rerun()

# =====================================================================
# History
# =====================================================================

st.divider()
st.subheader("📜 Audit Trail")

ok, records = api_json("GET", "/history")

if not ok:
    st.warning(f"Unable to load history: {records}")
elif not records:
    st.info("No recommendation history yet.")
else:
    for r in records:
        badge = {"draft": "🟡", "approved": "🟢", "superseded": "⚪"}.get(r["status"], "•")
        lineage = f" ← #{r['parent_id']}" if r["parent_id"] else ""
        shield = "🛡" if r["compliance_checked"] else "⚠️"
        rules = {"pass": "✅", "warn": "⚠️", "fail": "⛔"}.get(r.get("rule_status"), "–")
        flag = " ⚠️OVERRIDE" if r.get("overridden") else ""

        with st.expander(
            f"{badge} #{r['id']}{lineage} | {r['client']} | {r['status']} | "
            f"rules {rules} | {shield}{flag} | {r['date']}"
        ):
            if r.get("overridden"):
                st.warning(
                    f"**Approved via documented override.** "
                    f"Justification: _{r['override_reason']}_"
                )
            if r["feedback"]:
                st.markdown(f"**Advisor feedback:** {r['feedback']}")
            if not r["compliance_checked"]:
                st.caption("⚠️ No model compliance review recorded for this version.")
            st.markdown(r["recommendation"])