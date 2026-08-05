from backend.llm import generate
from datetime import date

def generate_report(client_data, recommendation):

    prompt = f"""

You are a professional financial advisor.

Generate a detailed wealth advisory report.

Report Date: {date.today().strftime("%B %d, %Y")}

Client Details

Name:
{client_data["name"]}

Risk Profile:
{client_data["risk_profile"]}

Portfolio Value:
${client_data["portfolio_value"]}

Investment Goal:
{client_data["investment_goal"]}

AI Recommendation:

{recommendation}

Create a professional report with the following sections:

1. Client Summary

2. Portfolio Analysis

3. Investment Recommendation

4. Risk Analysis

5. Suggested Asset Allocation

6. Advisor Notes

Requirements:
- Professional tone
- Easy to understand
- Clear headings
- Plain text only (no Markdown)
- Use EXACTLY the Report Date given above. Do not invent or infer a date.
- Do not invent a firm name, adviser name, licence number, or contact details.
  Write "Prepared by: [Advising Firm]" as a placeholder.
"""

    return generate(prompt)