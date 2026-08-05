"""Generate a draft investment recommendation for advisor review.

On the removed confidence score
-------------------------------
This prompt previously asked the model for a "Confidence Score (0-100%)" and
the UI displayed whatever number came back. That number was not calibrated
against anything -- it was a plausible-looking figure the model invented, sat
next to real money. It has been replaced with Key Assumptions and Limitations,
which carry information an advisor can actually verify or dispute.

If a numeric score is wanted later, derive it from the deterministic rule
checks rather than asking the model to grade itself.

On the allocation format
------------------------
The asset allocation lines are requested in a fixed `- Asset class: N%` shape
so `compliance_rules.py` can parse them and check concentration limits
arithmetically. Loose prose cannot be checked; structured output can.
"""

from backend.llm import generate


def generate_recommendation(client_data):
    prompt = f"""
You are an experienced financial advisor preparing a DRAFT recommendation for
review by a qualified human advisor. It is not a final personal
recommendation and will not be sent to the client without sign-off.

Client Details:
- Name: {client_data['name']}
- Risk Profile: {client_data['risk_profile']}
- Portfolio Value: ${client_data['portfolio_value']:,}
- Investment Goal: {client_data['investment_goal']}

Provide the following sections, using these exact headings:

1. Investment Recommendation
2. Reasoning
3. Risk Assessment
4. Suggested Asset Allocation
   List one asset class per line in exactly this format:
   - Asset class: N%
   The percentages must sum to 100.
5. Key Assumptions
   The specific assumptions this recommendation depends on, so the advisor can
   check each one against what they know about the client.
6. Limitations
   What information is missing, and what would make this recommendation
   unsuitable. Be concrete and honest rather than reassuring.

Requirements:
- Keep the response concise and professional.
- Do not invent a confidence score, probability, or expected return figure you
  cannot justify from the client details above.
- Do not claim certainty about future market performance.
"""

    return generate(prompt)