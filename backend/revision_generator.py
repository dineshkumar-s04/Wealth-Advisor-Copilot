from backend.llm import generate

def revise_recommendation(client_data, old_recommendation, advisor_feedback):

    prompt = f"""
You are a certified wealth advisor.

Revise the existing investment recommendation based on the advisor's feedback.

Client Details:
Name: {client_data["name"]}
Risk Profile: {client_data["risk_profile"]}
Portfolio Value: ${client_data["portfolio_value"]}
Investment Goal: {client_data["investment_goal"]}

Previous Recommendation:
{old_recommendation}

Advisor Feedback:
{advisor_feedback}

Instructions:
- Address the advisor's comments.
- Keep the recommendation aligned with the client's profile.
- Maintain a professional tone.
- Return only the revised recommendation.
"""

    return generate(prompt)