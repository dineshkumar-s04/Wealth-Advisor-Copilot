"""Deterministic compliance checks, evaluated in Python.

Why this exists
---------------
`compliance_checker.py` asks the language model whether its own advice is
compliant. That has no independent basis: the model wrote the recommendation,
so asking it to review the recommendation tends to produce approval. It is a
prompt for human attention, not a control.

This module is the control. It parses the asset allocation out of the
recommendation and checks it arithmetically against firm policy. It cannot be
talked out of a result, it produces the same answer every time for the same
input, and every finding cites the numbers that produced it.

The two run alongside each other and answer different questions:

    rules  -> "Does equity exposure of 78% fit the Moderate band of 40-65%?"
    model  -> "Is anything about this advice unsuitable for this client?"

Arithmetic belongs in the first. Judgement belongs in the second.

On the thresholds
-----------------
The numbers in POLICY are ILLUSTRATIVE DEFAULTS, not regulatory guidance. They
are collected in one place precisely so a deploying firm replaces them with its
own suitability policy. Nothing here constitutes financial or compliance
advice.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

# =====================================================================
# Firm policy
# =====================================================================
# Replace these with your firm's actual suitability parameters.

POLICY = {
    # Allocation must sum to 100%, within this tolerance for rounding.
    "allocation_tolerance_pct": 1.0,

    # Permitted equity exposure per risk profile, as (min, max) percentages.
    "equity_bands": {
        "conservative": (0.0, 35.0),
        "moderate": (35.0, 65.0),
        "aggressive": (55.0, 90.0),
    },

    # No single asset class may exceed this share of the portfolio.
    "max_single_class_pct": 70.0,

    # Minimum liquidity buffer.
    "min_cash_pct": 5.0,

    # Speculative exposure ceiling per risk profile.
    "max_alternatives_pct": {
        "conservative": 5.0,
        "moderate": 15.0,
        "aggressive": 25.0,
    },
}

PASS = "pass"
WARN = "warn"
FAIL = "fail"

# Worst-wins ordering when combining individual findings.
_SEVERITY = {PASS: 0, WARN: 1, FAIL: 2}


# =====================================================================
# Asset class recognition
# =====================================================================
# Checked in order: earlier patterns win, so "real estate equity" classifies as
# real estate rather than equity.

_CATEGORY_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("cash", ("cash", "money market", "liquid", "savings", "deposit",
              "treasury bill", "t-bill")),
    ("real_estate", ("real estate", "reit", "property", "realty")),
    ("alternatives", ("alternative", "commodit", "gold", "silver", "hedge",
                      "private equity", "venture", "crypto", "bitcoin",
                      "digital asset", "infrastructure", "derivative")),
    ("fixed_income", ("bond", "fixed income", "fixed-income", "treasur",
                      "gilt", "debenture", "debt", "credit", "corporate note",
                      "municipal")),
    ("equity", ("equit", "stock", "share", "large-cap", "large cap",
                "mid-cap", "mid cap", "small-cap", "small cap", "index fund",
                "mutual fund", "etf", "growth fund", "emerging market")),
]

CATEGORY_LABELS = {
    "equity": "Equity",
    "fixed_income": "Fixed income",
    "cash": "Cash & equivalents",
    "real_estate": "Real estate",
    "alternatives": "Alternatives",
    "unclassified": "Unclassified",
}


def classify(asset_name: str) -> str:
    """Map a free-text asset class name onto a policy category."""
    lowered = asset_name.lower()
    for category, needles in _CATEGORY_PATTERNS:
        if any(needle in lowered for needle in needles):
            return category
    return "unclassified"


# =====================================================================
# Allocation parsing
# =====================================================================

_HEADING_HINT = re.compile(r"asset\s+allocation", re.IGNORECASE)
_ANY_HEADING = re.compile(r"^\s*(#{1,6}\s|\d+\.\s*[A-Z])")
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")
_PERCENT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
_MARKUP = re.compile(r"[*_`#]+")


@dataclass
class Allocation:
    """Asset allocation parsed out of a recommendation."""

    entries: dict[str, float] = field(default_factory=dict)
    by_category: dict[str, float] = field(default_factory=dict)
    total: float = 0.0
    parsed: bool = False

    def pct(self, category: str) -> float:
        return self.by_category.get(category, 0.0)


def _clean_label(text: str) -> str:
    label = _MARKUP.sub("", text)
    label = label.split(":")[0]
    label = re.split(r"[—–-]{1,2}\s", label)[0]
    return label.strip(" .:-—–\t")


def _allocation_lines(text: str) -> list[str]:
    """Return the lines most likely to contain allocation entries.

    Prefers the "Asset Allocation" section when one is present. Falls back to
    every list item in the document, which is noisier but still filtered by the
    requirement that a line carry exactly one percentage and a short label.
    """
    lines = text.splitlines()

    start = None
    for index, line in enumerate(lines):
        if _HEADING_HINT.search(line):
            start = index + 1
            break

    if start is None:
        return lines

    section: list[str] = []
    blanks = 0
    for line in lines[start:]:
        if not line.strip():
            blanks += 1
            # Two consecutive blanks, or a new heading, ends the section.
            if blanks >= 2 and section:
                break
            continue
        if _ANY_HEADING.match(line) and section:
            break
        blanks = 0
        section.append(line)

    return section or lines


def parse_allocation(text: str) -> Allocation:
    """Extract `label: percentage` pairs from a recommendation."""
    allocation = Allocation()

    if not text:
        return allocation

    for raw in _allocation_lines(text):
        item = _LIST_ITEM.match(raw)
        candidate = item.group(1) if item else raw

        percents = _PERCENT.findall(candidate)
        if len(percents) != 1:
            # Zero percentages is prose; more than one is a range or a
            # sentence like "returns of 6-8% with drawdown under 15%".
            continue

        label = _clean_label(candidate[: candidate.index(percents[0])] or candidate)
        if not label or len(label) > 60:
            continue

        value = float(percents[0])
        if not 0.0 <= value <= 100.0:
            continue

        # Same label twice: keep the larger, rather than double-counting.
        allocation.entries[label] = max(allocation.entries.get(label, 0.0), value)

    if not allocation.entries:
        return allocation

    allocation.parsed = True
    allocation.total = round(sum(allocation.entries.values()), 2)

    for label, value in allocation.entries.items():
        category = classify(label)
        allocation.by_category[category] = round(
            allocation.by_category.get(category, 0.0) + value, 2
        )

    return allocation


# =====================================================================
# Findings
# =====================================================================

@dataclass
class Finding:
    rule_id: str
    title: str
    status: str
    detail: str
    observed: dict | None = None


@dataclass
class Evaluation:
    status: str
    findings: list[Finding]
    allocation: Allocation

    @property
    def blocking(self) -> bool:
        return self.status == FAIL

    def failures(self) -> list[Finding]:
        return [f for f in self.findings if f.status == FAIL]

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "findings": [asdict(f) for f in self.findings],
            "allocation": {
                "parsed": self.allocation.parsed,
                "total": self.allocation.total,
                "entries": self.allocation.entries,
                "by_category": self.allocation.by_category,
            },
            "policy": POLICY,
        }


def _band_for(risk_profile: str) -> tuple[float, float] | None:
    return POLICY["equity_bands"].get((risk_profile or "").strip().lower())


# ---- individual rules ----------------------------------------------

def _rule_parse(allocation: Allocation) -> Finding:
    if allocation.parsed:
        return Finding(
            "allocation_parsed",
            "Allocation is machine-readable",
            PASS,
            f"Parsed {len(allocation.entries)} asset class entries.",
            {"entries": allocation.entries},
        )
    return Finding(
        "allocation_parsed",
        "Allocation is machine-readable",
        WARN,
        "No asset allocation could be parsed, so the arithmetic checks below "
        "could not run. This is a formatting problem, not a suitability "
        "judgement — review manually.",
    )


def _rule_totals(allocation: Allocation) -> Finding:
    tolerance = POLICY["allocation_tolerance_pct"]
    drift = abs(allocation.total - 100.0)

    if drift <= tolerance:
        return Finding(
            "allocation_total",
            "Allocation sums to 100%",
            PASS,
            f"Total is {allocation.total:g}%.",
            {"total": allocation.total},
        )

    return Finding(
        "allocation_total",
        "Allocation sums to 100%",
        FAIL,
        f"Allocation sums to {allocation.total:g}%, which is {drift:g} "
        f"percentage points from 100% (tolerance {tolerance:g}).",
        {"total": allocation.total, "drift": round(drift, 2)},
    )


def _rule_equity_band(allocation: Allocation, risk_profile: str) -> Finding:
    band = _band_for(risk_profile)
    equity = allocation.pct("equity")

    if band is None:
        return Finding(
            "equity_band",
            "Equity exposure fits the risk profile",
            WARN,
            f"No policy band is defined for risk profile "
            f"{risk_profile or 'unspecified'!r}, so equity exposure of "
            f"{equity:g}% could not be checked.",
            {"equity_pct": equity, "risk_profile": risk_profile},
        )

    low, high = band
    observed = {
        "equity_pct": equity,
        "band_min": low,
        "band_max": high,
        "risk_profile": risk_profile,
    }

    if low <= equity <= high:
        return Finding(
            "equity_band",
            "Equity exposure fits the risk profile",
            PASS,
            f"Equity is {equity:g}%, within the {risk_profile} band of "
            f"{low:g}-{high:g}%.",
            observed,
        )

    direction = "above" if equity > high else "below"
    breach = round(equity - high if equity > high else low - equity, 2)

    return Finding(
        "equity_band",
        "Equity exposure fits the risk profile",
        FAIL,
        f"Equity is {equity:g}%, {breach:g} percentage points {direction} the "
        f"{risk_profile} band of {low:g}-{high:g}%.",
        observed | {"breach_pct": breach},
    )


def _rule_concentration(allocation: Allocation) -> Finding:
    cap = POLICY["max_single_class_pct"]

    if not allocation.by_category:
        return Finding(
            "concentration",
            "No excessive concentration",
            WARN,
            "No categories to check.",
        )

    category, value = max(allocation.by_category.items(), key=lambda kv: kv[1])
    label = CATEGORY_LABELS.get(category, category)
    observed = {"category": category, "pct": value, "cap": cap}

    if value <= cap:
        return Finding(
            "concentration",
            "No excessive concentration",
            PASS,
            f"Largest holding is {label} at {value:g}%, within the {cap:g}% cap.",
            observed,
        )

    return Finding(
        "concentration",
        "No excessive concentration",
        FAIL,
        f"{label} is {value:g}% of the portfolio, exceeding the {cap:g}% "
        f"single-class cap.",
        observed,
    )


def _rule_cash_floor(allocation: Allocation) -> Finding:
    floor = POLICY["min_cash_pct"]
    cash = allocation.pct("cash")
    observed = {"cash_pct": cash, "floor": floor}

    if cash >= floor:
        return Finding(
            "cash_floor",
            "Liquidity buffer maintained",
            PASS,
            f"Cash is {cash:g}%, at or above the {floor:g}% minimum.",
            observed,
        )

    return Finding(
        "cash_floor",
        "Liquidity buffer maintained",
        WARN,
        f"Cash is {cash:g}%, below the {floor:g}% liquidity minimum. Confirm "
        f"the client has an emergency buffer held elsewhere.",
        observed,
    )


def _rule_alternatives(allocation: Allocation, risk_profile: str) -> Finding:
    caps = POLICY["max_alternatives_pct"]
    cap = caps.get((risk_profile or "").strip().lower())
    value = allocation.pct("alternatives")

    if cap is None:
        return Finding(
            "alternatives_cap",
            "Speculative exposure within limits",
            WARN,
            f"No alternatives cap defined for {risk_profile or 'unspecified'!r}; "
            f"observed {value:g}%.",
            {"alternatives_pct": value},
        )

    observed = {"alternatives_pct": value, "cap": cap, "risk_profile": risk_profile}

    if value <= cap:
        return Finding(
            "alternatives_cap",
            "Speculative exposure within limits",
            PASS,
            f"Alternatives are {value:g}%, within the {risk_profile} cap of {cap:g}%.",
            observed,
        )

    return Finding(
        "alternatives_cap",
        "Speculative exposure within limits",
        FAIL,
        f"Alternatives are {value:g}%, exceeding the {risk_profile} cap of "
        f"{cap:g}%.",
        observed,
    )


def _rule_unclassified(allocation: Allocation) -> Finding | None:
    value = allocation.pct("unclassified")
    if value <= 0:
        return None

    return Finding(
        "unclassified_holdings",
        "All holdings recognised",
        WARN,
        f"{value:g}% of the portfolio could not be classified into a policy "
        f"category, so it was excluded from the band and cap checks. Review "
        f"these holdings manually.",
        {"unclassified_pct": value},
    )


# =====================================================================
# Entry point
# =====================================================================

def evaluate(client: dict, recommendation: str) -> Evaluation:
    """Check `recommendation` against POLICY for `client`.

    Deterministic and offline: no model call, no network, same input always
    yields the same result.
    """
    allocation = parse_allocation(recommendation)
    risk_profile = str(client.get("risk_profile", "") or "")

    findings = [_rule_parse(allocation)]

    if allocation.parsed:
        findings.extend([
            _rule_totals(allocation),
            _rule_equity_band(allocation, risk_profile),
            _rule_concentration(allocation),
            _rule_cash_floor(allocation),
            _rule_alternatives(allocation, risk_profile),
        ])
        unclassified = _rule_unclassified(allocation)
        if unclassified:
            findings.append(unclassified)

    status = max(findings, key=lambda f: _SEVERITY[f.status]).status

    return Evaluation(status=status, findings=findings, allocation=allocation)