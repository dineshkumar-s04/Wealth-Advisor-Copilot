from backend.llm import generate

def check_compliance(client_data, recommendation):

    prompt = f"""
You are a financial compliance officer.

Review the recommendation below.

Client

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

Evaluate against these rules:

1. Recommendation must match the client's risk profile.

2. Avoid excessive concentration in one asset class.

3. Recommendation should support the client's investment goal.

4. Mention any potential compliance concerns.

Return exactly this format:

Overall Status

Passed Rules

Warnings

Compliance Summary
"""

    return generate(prompt)