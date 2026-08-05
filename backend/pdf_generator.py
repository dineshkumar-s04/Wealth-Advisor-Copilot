"""Render an approved client report to PDF.

Why this file is more than a loop
---------------------------------
reportlab's `Paragraph` does not take plain text -- it parses a small XML-like
markup language. Two consequences the original version tripped over:

1. Any `<` or `&` in the report was interpreted as markup. An unclosed tag
   such as the `<b>` in "Hold >60% <b>bonds" raised ValueError and took out
   the final step of the workflow. Model output is not trusted input, so every
   line is escaped before reportlab sees it.

2. The report prompt asks for plain text, but the underlying recommendation is
   markdown, and it leaks through. `**Equities**` was rendering literally,
   asterisks and all, in a document sent to a client.

So the pipeline is: escape everything first, then deliberately re-introduce
the small set of markup we actually want. Doing it in that order means a
stray `<b>` from the model becomes visible text rather than broken markup.
"""

import logging
import re
from io import BytesIO
from xml.sax.saxutils import escape, unescape

logger = logging.getLogger(__name__)

_TAG = re.compile(r"<[^>]*>")

from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

# One alternating pattern rather than three sequential substitutions.
#
# Applying bold, italic and code as separate passes let their matched spans
# interleave, emitting crossed tags such as `<i>..<font>..</i>..</font>` --
# which reportlab rejects. A fuzz run over 3000 random strings hit this 38
# times. A single pass cannot produce overlapping matches, so the output is
# always well-formed.
_INLINE_MARKUP = re.compile(
    r"\*\*(?P<bold>[^\n]+?)\*\*"
    r"|(?<!\*)\*(?P<italic>[^*\n]+?)\*(?!\*)"
    r"|`(?P<code>[^`\n]+?)`"
)

_HEADING = re.compile(r"^(#{1,4})\s+(.*)$")
_BULLET = re.compile(r"^\s*[-*•]\s+(.*)$")
_NUMBERED = re.compile(r"^\s*(\d+)[.)]\s+(.*)$")
_RULE = re.compile(r"^\s*([-*_])\1{2,}\s*$")

# "Name:", "Risk Profile:", "Portfolio Value: $250,000" -- a field label, not
# prose. Merging these into the following paragraph is always wrong, so they
# are emitted standalone even though markdown would soft-wrap them together.
_LABEL = re.compile(r"^[A-Z][A-Za-z &/()'-]{1,40}:(\s|$)")


def _inline(text: str) -> str:
    """Escape a line, then apply the inline markup we choose to support."""
    safe = escape(text)

    def replace(match: re.Match) -> str:
        if match.group("bold") is not None:
            return f"<b>{match.group('bold')}</b>"
        if match.group("italic") is not None:
            return f"<i>{match.group('italic')}</i>"
        return f"<font face=\'Courier\'>{match.group('code')}</font>"

    return _INLINE_MARKUP.sub(replace, safe)


def _paragraph(text: str, style, bullet: str | None = None) -> Paragraph:
    """Build a Paragraph, degrading to plain text rather than raising.

    `_inline` should always emit well-formed markup, but this function is the
    last thing between untrusted model output and a failed download. If any
    input ever does slip through, the advisor gets a correct PDF with one
    unstyled line -- not a 500 on the final click of the workflow.
    """
    try:
        return Paragraph(text, style, bulletText=bullet)
    except Exception:  # noqa: BLE001 - reportlab raises several types
        logger.warning("Falling back to plain text for a report line")
        return Paragraph(escape(_strip_markup(text)), style, bulletText=bullet)


def _strip_markup(text: str) -> str:
    """Recover readable text from markup that failed to parse."""
    return _TAG.sub("", unescape(text))


def _styles():
    sheet = getSampleStyleSheet()

    body = ParagraphStyle(
        "ReportBody",
        parent=sheet["BodyText"],
        fontSize=10.5,
        leading=15,
        spaceAfter=6,
        alignment=TA_LEFT,
    )

    heading_sizes = {1: 16, 2: 13, 3: 11.5, 4: 10.5}
    headings = {
        level: ParagraphStyle(
            f"ReportHeading{level}",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=size,
            leading=size + 4,
            spaceBefore=10 if level > 1 else 0,
            spaceAfter=5,
        )
        for level, size in heading_sizes.items()
    }

    bullet = ParagraphStyle(
        "ReportBullet",
        parent=body,
        leftIndent=16,
        bulletIndent=4,
        spaceAfter=3,
    )

    return body, headings, bullet


def create_pdf(report_text: str) -> bytes:
    """Render `report_text` to PDF bytes.

    Accepts arbitrary model output without raising: unbalanced tags, ampersands
    and angle brackets are all rendered as literal characters.
    """
    body, headings, bullet_style = _styles()

    story = []
    pending_text: list[str] = []

    def flush_text():
        """Emit buffered body lines as one paragraph.

        Markdown treats a single newline as a soft wrap, so joining before
        rendering both fixes emphasis spanning a line break and lets reportlab
        wrap to the page width instead of inheriting the model's line breaks.
        """
        if not pending_text:
            return
        story.append(_paragraph(_inline(" ".join(pending_text)), body))
        pending_text.clear()

    for raw_line in (report_text or "").splitlines():
        line = raw_line.rstrip()

        if not line.strip():
            flush_text()
            story.append(Spacer(1, 5))
            continue

        if _RULE.match(line):
            flush_text()
            story.append(Spacer(1, 9))
            continue

        heading = _HEADING.match(line)
        if heading:
            flush_text()
            level = min(len(heading.group(1)), 4)
            story.append(_paragraph(_inline(heading.group(2)), headings[level]))
            continue

        bullet = _BULLET.match(line)
        if bullet:
            flush_text()
            story.append(
                _paragraph(_inline(bullet.group(1)), bullet_style, bullet="\u2022")
            )
            continue

        numbered = _NUMBERED.match(line)
        if numbered:
            flush_text()
            number, text = numbered.groups()
            story.append(
                _paragraph(f"<b>{escape(number)}.</b> {_inline(text)}", body)
            )
            continue

        # Field labels stand alone; prose accumulates and reflows.
        if _LABEL.match(line.strip()):
            flush_text()
            story.append(_paragraph(_inline(line.strip()), body))
            continue

        pending_text.append(line.strip())

    flush_text()

    # reportlab raises on an empty story; an empty report is a data problem for
    # the caller to notice, not a crash for the advisor to hit.
    if not story:
        story.append(_paragraph("(This report is empty.)", body))

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="Wealth Advisory Report",
    )
    doc.build(story)

    pdf = buffer.getvalue()
    buffer.close()
    return pdf