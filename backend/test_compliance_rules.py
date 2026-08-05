"""Tests for the deterministic compliance rules.

These are the tests that matter most in this project, because this module is
the one thing in it that makes a claim independent of the language model. If
`evaluate()` is wrong, the control it provides is illusory.

No model calls, no network. Everything here is arithmetic.
"""

import pytest

from backend.compliance_rules import (
    FAIL,
    PASS,
    POLICY,
    WARN,
    Allocation,
    classify,
    evaluate,
    parse_allocation,
)


def finding(evaluation, rule_id):
    return next(f for f in evaluation.findings if f.rule_id == rule_id)


def status_of(evaluation, rule_id):
    return finding(evaluation, rule_id).status


def allocation_text(**pairs) -> str:
    lines = "\n".join(f"- {name.replace('_', ' ')}: {pct}%" for name, pct in pairs.items())
    return f"## Suggested Asset Allocation\n\n{lines}\n"


# =====================================================================
# Determinism -- the whole point of this module
# =====================================================================

def test_same_input_always_gives_the_same_result():
    text = allocation_text(Equities=55, Bonds=35, Cash=10)
    client = {"risk_profile": "Moderate"}

    results = [evaluate(client, text).to_dict() for _ in range(20)]

    assert all(r == results[0] for r in results)


def test_evaluation_makes_no_model_call(monkeypatch):
    """If this module ever reaches for the LLM, the control is compromised."""
    import backend.llm as llm

    def forbidden(prompt):
        raise AssertionError("compliance rules must not call the model")

    monkeypatch.setattr(llm, "generate", forbidden)

    evaluate(
        {"risk_profile": "Moderate"},
        allocation_text(Equities=50, Bonds=40, Cash=10),
    )


# =====================================================================
# Allocation parsing
# =====================================================================

def test_parses_the_requested_format():
    result = parse_allocation(allocation_text(Equities=60, Bonds=30, Cash=10))

    assert result.parsed
    assert result.total == 100.0
    assert result.by_category == {"equity": 60.0, "fixed_income": 30.0, "cash": 10.0}


def test_parses_markdown_with_percent_before_colon():
    """Real model output puts the figure in the label: `**Equities — 60%:** ...`"""
    text = """Suggested Asset Allocation
- **Equities — 60%:** large-cap index exposure
- **Fixed Income — 35%:** government bonds
- **Cash — 5%:** liquidity buffer
"""
    result = parse_allocation(text)

    assert result.parsed
    assert result.by_category["equity"] == 60.0
    assert result.total == 100.0


@pytest.mark.parametrize(
    "line",
    [
        "- Equities: 60%",
        "* Equities: 60 %",
        "1. Equities: 60%",
        "- **Equities:** 60%",
        "• Equities — 60%",
        "- Equities (large cap): 60%",
    ],
)
def test_bullet_and_label_variations(line):
    result = parse_allocation(f"Asset Allocation\n{line}\n- Cash: 40%")
    assert result.by_category.get("equity") == 60.0


def test_prose_percentages_are_not_mistaken_for_allocations():
    """A sentence with two percentages is not an allocation entry."""
    text = """## Suggested Asset Allocation

- Equities: 60%
- Bonds: 40%

## Rationale

Targeting returns of 6-8% annually with drawdown below 15%.
Historical volatility stayed under 12% in stress periods.
"""
    result = parse_allocation(text)

    assert result.total == 100.0
    assert set(result.by_category) == {"equity", "fixed_income"}


def test_unparseable_text_reports_cleanly():
    result = parse_allocation("A balanced portfolio is recommended.")

    assert not result.parsed
    assert result.total == 0.0


@pytest.mark.parametrize("text", ["", None, "   ", "%", "100%"])
def test_degenerate_input_does_not_crash(text):
    parse_allocation(text)  # type: ignore[arg-type]


def test_out_of_range_percentages_are_ignored():
    result = parse_allocation("Asset Allocation\n- Equities: 250%\n- Cash: 100%")
    assert "Equities" not in result.entries


# =====================================================================
# Classification
# =====================================================================

@pytest.mark.parametrize(
    "name,expected",
    [
        ("Equities", "equity"),
        ("Growth Stocks", "equity"),
        ("Large-cap index fund", "equity"),
        ("Government Bonds", "fixed_income"),
        ("Fixed Income", "fixed_income"),
        ("Treasury notes", "fixed_income"),
        ("Cash & Equivalents", "cash"),
        ("Money Market", "cash"),
        ("REITs", "real_estate"),
        ("Real Estate", "real_estate"),
        ("Gold", "alternatives"),
        ("Cryptocurrency", "alternatives"),
        ("Private Equity", "alternatives"),
        ("Widgets", "unclassified"),
    ],
)
def test_classification(name, expected):
    assert classify(name) == expected


def test_real_estate_wins_over_equity():
    """Ordering matters: 'real estate equity' is property, not equity."""
    assert classify("Real Estate Equity") == "real_estate"


def test_private_equity_is_alternatives_not_equity():
    assert classify("Private Equity Fund") == "alternatives"


# =====================================================================
# Rule: allocation totals
# =====================================================================

def test_total_of_100_passes():
    ev = evaluate({"risk_profile": "Moderate"}, allocation_text(Equities=50, Bonds=40, Cash=10))
    assert status_of(ev, "allocation_total") == PASS


def test_total_within_tolerance_passes():
    ev = evaluate({"risk_profile": "Moderate"}, allocation_text(Equities=50, Bonds=40, Cash=9))
    assert status_of(ev, "allocation_total") == PASS


def test_total_outside_tolerance_fails_with_the_number():
    ev = evaluate({"risk_profile": "Moderate"}, allocation_text(Equities=50, Bonds=40, Cash=25))

    result = finding(ev, "allocation_total")
    assert result.status == FAIL
    assert "115" in result.detail
    assert result.observed is not None
    assert result.observed["total"] == 115.0


# =====================================================================
# Rule: equity band per risk profile
# =====================================================================

@pytest.mark.parametrize(
    "profile,equity,expected",
    [
        ("Conservative", 20, PASS),
        ("Conservative", 35, PASS),   # boundary is inclusive
        ("Conservative", 60, FAIL),
        ("Moderate", 35, PASS),
        ("Moderate", 55, PASS),
        ("Moderate", 65, PASS),
        ("Moderate", 80, FAIL),
        ("Moderate", 20, FAIL),       # too low also fails suitability
        ("Aggressive", 75, PASS),
        ("Aggressive", 95, FAIL),
    ],
)
def test_equity_bands(profile, equity, expected):
    rest = 100 - equity
    text = allocation_text(Equities=equity, Bonds=rest - 10, Cash=10)
    ev = evaluate({"risk_profile": profile}, text)
    assert status_of(ev, "equity_band") == expected


def test_band_failure_states_the_breach_size():
    ev = evaluate(
        {"risk_profile": "Conservative"},
        allocation_text(Equities=85, Cash=15),
    )
    result = finding(ev, "equity_band")

    assert result.status == FAIL
    assert "85" in result.detail
    assert "0-35" in result.detail
    assert result.observed is not None
    assert result.observed["breach_pct"] == 50.0


def test_profile_case_and_whitespace_insensitive():
    text = allocation_text(Equities=50, Bonds=40, Cash=10)
    assert status_of(evaluate({"risk_profile": "  moderate "}, text), "equity_band") == PASS


def test_unknown_profile_warns_rather_than_passing_silently():
    ev = evaluate(
        {"risk_profile": "Ultra Yolo"},
        allocation_text(Equities=95, Cash=5),
    )
    assert status_of(ev, "equity_band") == WARN


def test_missing_profile_warns():
    ev = evaluate({}, allocation_text(Equities=50, Bonds=40, Cash=10))
    assert status_of(ev, "equity_band") == WARN


# =====================================================================
# Rule: concentration, cash floor, alternatives
# =====================================================================

def test_concentration_cap_breach_fails():
    ev = evaluate(
        {"risk_profile": "Aggressive"},
        allocation_text(Equities=85, Cash=15),
    )
    result = finding(ev, "concentration")

    assert result.status == FAIL
    assert result.observed is not None
    assert result.observed["pct"] == 85.0
    assert result.observed["cap"] == POLICY["max_single_class_pct"]


def test_concentration_aggregates_across_similar_names():
    """Two equity lines that each pass individually must fail combined."""
    text = """Asset Allocation
- Large-cap Stocks: 40%
- Small-cap Equities: 35%
- Emerging Market Equities: 15%
- Cash: 10%
"""
    ev = evaluate({"risk_profile": "Aggressive"}, text)

    assert ev.allocation.by_category["equity"] == 90.0
    assert status_of(ev, "concentration") == FAIL


def test_cash_below_floor_warns_but_does_not_block():
    ev = evaluate({"risk_profile": "Moderate"}, allocation_text(Equities=60, Bonds=38, Cash=2))

    assert status_of(ev, "cash_floor") == WARN
    assert ev.status != FAIL  # a warning alone must not block approval


def test_alternatives_cap_is_profile_dependent():
    text = allocation_text(Equities=30, Bonds=50, Cash=10, Gold=10)

    assert status_of(evaluate({"risk_profile": "Conservative"}, text), "alternatives_cap") == FAIL
    assert status_of(evaluate({"risk_profile": "Moderate"}, text), "alternatives_cap") == PASS


def test_unclassified_holdings_warn_and_are_excluded():
    text = allocation_text(Equities=50, Bonds=30, Cash=10, Widgets=10)
    ev = evaluate({"risk_profile": "Moderate"}, text)

    assert status_of(ev, "unclassified_holdings") == WARN
    assert ev.allocation.by_category["unclassified"] == 10.0  # noqa
    # Excluded from the equity figure, not silently folded in.
    assert ev.allocation.by_category["equity"] == 50.0


# =====================================================================
# Overall status aggregation
# =====================================================================

def test_clean_allocation_passes_overall():
    ev = evaluate({"risk_profile": "Moderate"}, allocation_text(Equities=55, Bonds=35, Cash=10))

    assert ev.status == PASS
    assert not ev.blocking
    assert ev.failures() == []


def test_worst_finding_determines_overall_status():
    ev = evaluate({"risk_profile": "Conservative"}, allocation_text(Equities=90, Cash=10))

    assert ev.status == FAIL
    assert ev.blocking
    assert len(ev.failures()) >= 2


def test_unparseable_allocation_warns_rather_than_failing():
    """A formatting problem is not a suitability judgement."""
    ev = evaluate({"risk_profile": "Moderate"}, "A balanced approach is advised.")

    assert ev.status == WARN
    assert not ev.blocking
    assert status_of(ev, "allocation_parsed") == WARN


def test_every_finding_carries_a_human_readable_detail():
    ev = evaluate({"risk_profile": "Conservative"}, allocation_text(Equities=90, Cash=10))

    for f in ev.findings:
        assert f.detail and len(f.detail) > 10
        assert f.title
        assert f.status in {PASS, WARN, FAIL}


def test_to_dict_is_json_serialisable():
    import json

    ev = evaluate({"risk_profile": "Moderate"}, allocation_text(Equities=55, Bonds=35, Cash=10))
    restored = json.loads(json.dumps(ev.to_dict()))

    assert restored["status"] == PASS
    assert restored["allocation"]["total"] == 100.0
    assert restored["policy"]["max_single_class_pct"] == POLICY["max_single_class_pct"]


def test_policy_is_included_so_findings_are_reproducible():
    """Storing the thresholds alongside the result means an old finding can
    still be interpreted after policy changes."""
    ev = evaluate({"risk_profile": "Moderate"}, allocation_text(Equities=55, Bonds=35, Cash=10))
    assert ev.to_dict()["policy"] == POLICY