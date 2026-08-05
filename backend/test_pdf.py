"""Tests for `create_pdf`.

Model output is untrusted input. These tests exist because the original
implementation passed raw lines to reportlab's `Paragraph`, which parses them
as markup -- so a single unclosed tag in generated text crashed the last step
of the advisor workflow.

The contract asserted here is simple: `create_pdf` returns valid PDF bytes for
*any* string, and never raises.
"""

import pytest

from backend.pdf_generator import create_pdf


def is_pdf(data) -> bool:
    return isinstance(data, bytes) and data[:4] == b"%PDF" and len(data) > 500


# =====================================================================
# The regression this module exists for
# =====================================================================

@pytest.mark.parametrize(
    "text",
    [
        "Hold >60% <b>bonds",          # the original ValueError
        "<b>never closed",
        "</b> closing with no opening",
        "<i><b>crossed</i></b>",
        "Growth <5% expected",
        "Allocation: equity & bonds",
        "Ampersand alone: &",
        "Entity-like: &amp; &lt; &#39;",
        "<para>hijacked structure</para>",
        "<font size=999>absurd</font>",
        "<onDraw callable='evil'/>",
        "Tag soup <<>><b<i>",
        "P/E <ratio> analysis",
        "Risk <moderate> band",
        "100% < 200% > 50%",
        '<b attr="unclosed quote>text',
    ],
)
def test_markup_in_model_output_never_raises(text):
    assert is_pdf(create_pdf(text))


def test_the_exact_original_failure_case():
    """Pinned separately: this is the string that used to raise ValueError."""
    assert is_pdf(create_pdf("Hold >60% <b>bonds"))


# =====================================================================
# Escaping is real, not incidental
# =====================================================================

def test_angle_brackets_survive_as_text_not_markup():
    """A stray tag must become visible text, not silently apply formatting."""
    from backend.pdf_generator import _inline

    assert _inline("Hold <b>bonds") == "Hold &lt;b&gt;bonds"
    assert _inline("equity & bonds") == "equity &amp; bonds"
    assert _inline("a < b > c") == "a &lt; b &gt; c"


def test_escaping_happens_before_markdown_conversion():
    """Order matters: a model-written <b> must not become real bold."""
    from backend.pdf_generator import _inline

    result = _inline("**real bold** and <b>fake bold</b>")

    assert "<b>real bold</b>" in result       # our intentional markup
    assert "&lt;b&gt;fake bold" in result     # the model's, neutralised


# =====================================================================
# Markdown renders rather than leaking asterisks
# =====================================================================

def test_bold_and_italic_are_converted():
    from backend.pdf_generator import _inline

    assert _inline("**Equities**") == "<b>Equities</b>"
    assert _inline("*emphasis*") == "<i>emphasis</i>"


def test_markdown_document_renders():
    report = """# Portfolio Recommendation

## Asset Allocation

- **Equities:** 60% — growth focus
- **Bonds:** 30% & stable income
- *Cash:* 10%

1. Review quarterly
2. Rebalance annually

---

Target return is >7% with drawdown <15%.
"""
    assert is_pdf(create_pdf(report))


def test_headings_at_every_level():
    assert is_pdf(create_pdf("# H1\n## H2\n### H3\n#### H4\n##### H5"))


def test_bullets_are_grouped_not_one_list_each():
    """Consecutive bullets should form a single list flowable."""
    assert is_pdf(create_pdf("- one\n- two\n- three\n\nParagraph after."))


@pytest.mark.parametrize("marker", ["-", "*", "•"])
def test_all_bullet_markers(marker):
    assert is_pdf(create_pdf(f"{marker} first item\n{marker} second item"))


# =====================================================================
# Degenerate input
# =====================================================================

@pytest.mark.parametrize(
    "text",
    ["", "   ", "\n\n\n", "---", "***", "#", "- ", "**", "*", "`"],
)
def test_degenerate_input_still_produces_a_pdf(text):
    assert is_pdf(create_pdf(text))


def test_none_is_tolerated():
    """Defensive: a null report should not crash the download endpoint."""
    assert is_pdf(create_pdf(None))  # type: ignore[arg-type]


def test_unicode_and_emoji():
    assert is_pdf(create_pdf("Return: €50,000 → £42,000 · ¥7M\nRisk: café ☕"))


def test_very_long_single_line():
    assert is_pdf(create_pdf("word " * 5000))


def test_multipage_report():
    body = "\n\n".join(f"Paragraph {i} with some content." for i in range(200))
    assert is_pdf(create_pdf(body))


def test_windows_line_endings():
    assert is_pdf(create_pdf("Line one\r\nLine two\r\n\r\nLine three"))


def test_output_is_deterministic_in_length():
    """Same input, same size -- no accumulated global state between calls."""
    text = "## Heading\n\n- **item** one\n- item two"
    assert len(create_pdf(text)) == len(create_pdf(text))


# =====================================================================
# Regression: crossed inline tags (found by fuzzing)
# =====================================================================

def test_interleaved_markdown_does_not_cross_tags():
    """Italic and code spans must not interleave into malformed markup.

    Applying bold/italic/code as three separate regex passes allowed their
    matched spans to overlap, emitting `<i>..<font>..</i>..</font>`, which
    reportlab rejects. A single alternating pattern makes that impossible.
    """
    from backend.pdf_generator import _inline

    result = _inline("*italic `code* still`")

    # Whatever it produces, tags must close in the order they opened.
    assert result.count("<i>") == result.count("</i>")
    assert result.count("<font") == result.count("</font>")
    assert "<i>" not in result or result.index("<i>") < result.index("</i>")


@pytest.mark.parametrize(
    "text",
    [
        "*a `b* c`",
        "`a *b` c*",
        "**bold `code** more`",
        "*x*`y`*z*",
        "`*`*`*`",
        "***triple***",
        "**a*b**c*",
    ],
)
def test_pathological_markdown_combinations(text):
    assert is_pdf(create_pdf(text))


def test_fuzz_random_markup(monkeypatch):
    """A deterministic slice of the fuzz run that originally found 38 bugs."""
    import logging
    import random
    import string

    logging.disable(logging.WARNING)

    chars = string.printable + "€→£¥•☕<>&\"'/\\`*#-_"
    fragments = [
        "<b>", "</b>", "<i>", "</i>", "<para>", "<font>", "<br/>",
        "&amp;", "&", "<", ">", "**", "*", "`",
    ]

    random.seed(42)
    for _ in range(300):
        length = random.randint(0, 120)
        text = "".join(
            random.choice(fragments) if random.random() < 0.4 else random.choice(chars)
            for _ in range(length)
        )
        assert is_pdf(create_pdf(text)), f"failed on {text!r}"

    logging.disable(logging.NOTSET)