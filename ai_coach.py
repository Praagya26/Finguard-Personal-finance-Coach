"""AI Coach module powered by Gemini 2.5 Flash with a rule-based fallback."""

from __future__ import annotations

import json
import os
import re
from typing import Any

DISCLAIMER = (
    "*Disclaimer: FinGuard offers automated budgeting insights for informational purposes only "
    "and does not constitute professional financial advice.*"
)

SYSTEM_PROMPT = """You are FinGuard, a supportive, sharp AI personal finance and overspending coach for Indian users (INR / ₹).
Rules:
1. Ground EVERY number, merchant, category, subscription, and balance strictly in the provided JSON financial summary. Never invent figures.
2. Format all currency values in Indian Rupees (₹) using standard Indian/comma formatting (e.g., ₹3,500, ₹1,500).
3. Be concise, empathetic, and actionable (3–5 short bullet points or 2 brief paragraphs).
4. If the user asks whether they can afford a purchase, compare the item's price against both `current_balance` and `projected_eom_balance`, state what the projected month-end balance would become after the purchase, and clearly advise Yes / Proceed with Caution / Wait.
5. End with a single brief non-financial-advice disclaimer.
"""


def _extract_amount_inr(question: str) -> float | None:
    """Extract the most likely INR purchase amount mentioned in the user's question."""
    currency_match = re.search(
        r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)", question, flags=re.IGNORECASE
    )
    if currency_match:
        return float(currency_match.group(1).replace(",", ""))

    # Fallback: standalone number (excluding common years like 2024-2029)
    for num_str in re.findall(r"\b(\d[\d,]*(?:\.\d+)?)\b", question):
        val = float(num_str.replace(",", ""))
        if val >= 10 and val not in {2024, 2025, 2026, 2027, 2028}:
            return val
    return None


def _fmt_inr(amount: float) -> str:
    """Format a numeric value as ₹X,XXX."""
    sign = "-" if amount < 0 else ""
    return f"{sign}₹{abs(amount):,.0f}"


def _rule_based_coach(question: str, summary: dict[str, Any]) -> str:
    """Deterministic, summary-grounded coach response when Gemini API is unavailable."""
    forecast = summary.get("forecast", {})
    curr_bal = float(forecast.get("current_balance", 0.0))
    proj_eom = float(forecast.get("projected_eom_balance", 0.0))
    risk = str(forecast.get("risk_status", "Caution"))
    days_left = max(0, int(forecast.get("days_in_month", 30)) - int(forecast.get("days_elapsed", 0)))
    sub_burn = float(summary.get("subscription_burn", 0.0))
    subs = summary.get("subscriptions", [])
    top_cats = summary.get("top_3_categories", [])
    anomalies = summary.get("recent_anomalies", [])

    q_lower = question.lower()
    amount = _extract_amount_inr(question)

    lines: list[str] = []

    if amount is not None:
        after_curr = curr_bal - amount
        after_eom = proj_eom - amount

        if after_curr < 0:
            verdict = "**Verdict: Hold off for now.**"
            detail = (
                f"A {_fmt_inr(amount)} purchase exceeds your current balance of {_fmt_inr(curr_bal)} "
                f"(you'd be short by {_fmt_inr(abs(after_curr))})."
            )
        elif after_eom < 1000:
            verdict = "**Verdict: Better to wait (Cash-Crunch Risk).**"
            detail = (
                f"While your current balance is {_fmt_inr(curr_bal)}, your projected month-end balance "
                f"is {_fmt_inr(proj_eom)} (**{risk}**) with {days_left} days left. Spending {_fmt_inr(amount)} "
                f"now would push your month-end projection down to **{_fmt_inr(after_eom)}**."
            )
        elif after_eom < 5000:
            verdict = "**Verdict: Proceed with caution.**"
            detail = (
                f"You can cover {_fmt_inr(amount)} from your current {_fmt_inr(curr_bal)} balance, "
                f"leaving {_fmt_inr(after_curr)} today, and a tight projected month-end cushion of "
                f"**{_fmt_inr(after_eom)}** (down from {_fmt_inr(proj_eom)})."
            )
        else:
            verdict = "**Verdict: Yes, you can afford this comfortably.**"
            detail = (
                f"After spending {_fmt_inr(amount)}, your current balance would be {_fmt_inr(after_curr)} "
                f"and your projected month-end balance stays **Safe** at **{_fmt_inr(after_eom)}**."
            )

        lines.append(verdict)
        lines.append("")
        lines.append(f"- **Impact:** {detail}")
        if top_cats:
            top_cat = top_cats[0]
            lines.append(
                f"- **Where to save:** Your highest spend this month is **{top_cat['category']}** "
                f"({_fmt_inr(top_cat['amount_inr'])}, {top_cat['share_pct']}% of monthly spend)."
            )
        if sub_burn > 0:
            lines.append(
                f"- **Fixed commitments:** You also carry {_fmt_inr(sub_burn)}/month across "
                f"{len(subs)} recurring subscriptions."
            )
    elif any(kw in q_lower for kw in ("sub", "netflix", "spotify", "gym", "recurring", "burn")):
        lines.append(
            f"You have **{len(subs)} active recurring subscriptions** totaling **{_fmt_inr(sub_burn)}/month**:"
        )
        lines.append("")
        for sub in subs[:5]:
            lines.append(
                f"- **{sub['merchant']}** ({sub['category']}): {_fmt_inr(sub['amount_inr'])}/mo via {sub['payment_mode']}"
            )
        if not subs:
            lines.append("- No fixed monthly subscriptions were detected in this dataset.")
        lines.append(
            f"- **Outlook:** Current balance is {_fmt_inr(curr_bal)} with a projected month-end balance of "
            f"{_fmt_inr(proj_eom)} (**{risk}**)."
        )
    else:
        lines.append(f"Here is your current financial pulse (**{risk}**):")
        lines.append("")
        lines.append(
            f"- **Balances:** Current balance is **{_fmt_inr(curr_bal)}**, and projected month-end balance "
            f"is **{_fmt_inr(proj_eom)}** ({days_left} days remaining)."
        )
        if top_cats:
            cats_str = ", ".join(
                f"{c['category']} ({_fmt_inr(c['amount_inr'])})" for c in top_cats
            )
            lines.append(f"- **Top 3 Categories:** {cats_str}.")
        lines.append(
            f"- **Subscription Burn:** {_fmt_inr(sub_burn)}/month across {len(subs)} recurring charges."
        )
        if anomalies:
            top_anom = anomalies[0]
            lines.append(
                f"- **Recent Spike:** {top_anom['merchant']} for {_fmt_inr(top_anom['amount_inr'])} "
                f"on {top_anom['date']} ({top_anom['reason']})."
            )

    lines.append("")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def ask_ai_coach(
    question: str,
    spending_summary: dict[str, Any],
    api_key: str | None = None,
) -> dict[str, str]:
    """Answer a user budgeting question via Gemini 2.5 Flash or smart rule-based fallback."""
    clean_question = (question or "").strip()
    if not clean_question:
        return {
            "reply": "Ask me anything about your spending, subscriptions, or whether you can afford a purchase in ₹!",
            "provider": "Rule-Based Coach",
        }

    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        return {
            "reply": _rule_based_coach(clean_question, spending_summary),
            "provider": "Smart Rule-Based Fallback (No API Key)",
        }

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=resolved_key)
        prompt = (
            "User's Financial Summary JSON:\n"
            f"```json\n{json.dumps(spending_summary, indent=2)}\n```\n\n"
            f"User Question: {clean_question}"
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.3,
            ),
        )
        text = (response.text or "").strip()
        if not text:
            raise ValueError("Empty response from Gemini API.")
        return {
            "reply": text,
            "provider": "Gemini 2.5 Flash",
        }
    except Exception as exc:
        fallback_reply = _rule_based_coach(clean_question, spending_summary)
        return {
            "reply": fallback_reply,
            "provider": f"Smart Rule-Based Fallback ({type(exc).__name__})",
        }
