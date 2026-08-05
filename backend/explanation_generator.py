"""Explain why a stored recommendation was produced.

The "Confidence Explanation" heading was removed alongside the fabricated
confidence score it referred to: asking the model to justify a number it had
invented produced confident-sounding text with nothing underneath it.

It is replaced by "Evidence and Gaps", which asks which parts of the advice
follow from the client profile and which are the model's own inference. That
distinction is the thing an advisor actually needs in order to review.
"""

from backend.llm import generate


def generate_explanation(client_data, recommendation):

    prompt = f"""
You are an experienced Financial Advisor.

A recommendation has already been generated.

Explain WHY this recommendation was produced.

Client Details

Name:
{client_data["name"]}

Risk Profile:
{client_data["risk_profile"]}

Portfolio Value:
{client_data["portfolio_value"]}

Investment Goal:
{client_data["investment_goal"]}

Recommendation

{recommendation}

Generate the explanation using exactly these headings.

Client Risk Profile

Portfolio Analysis

Investment Goal

Reasoning

Assumptions

Evidence and Gaps
Under this heading, separate clearly:
- Which parts of the recommendation follow directly from the client details above.
- Which parts are inference or general practice rather than client-specific.
- What client information is missing that would change the advice.

Keep the explanation professional and concise. Do not assert a confidence
level or probability that cannot be derived from the client details.
"""

    return generate(prompt)