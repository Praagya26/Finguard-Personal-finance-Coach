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

SYSTEM_PROMPT = """You are FinGuard, a supportive, sharp AI personal finance and overspending coach for Indian students and young professionals (INR / ₹).
Rules:
1. Ground EVERY number, merchant, category, subscription, and balance strictly in the provided JSON financial summary. Never invent figures.
2. Format all currency values in Indian Rupees (₹) using standard comma formatting (e.g., ₹3,500, ₹1,500).
3. Be concise, empathetic, and actionable (3–5 short bullet points or 2 brief paragraphs).
4. If the user asks whether they can afford a purchase, compare the item's price against both `current_balance` and `projected_eom_balance`, state what the projected month-end balance would become after the purchase, give a clear verdict (**Yes** / **Proceed with Caution** / **Wait**), and suggest a concrete trade-off grounded in their `top_3_categories`, `subscriptions`, or `recent_anomalies`.
5. End with a single brief non-financial-advice disclaimer.
"""


def _extract_amount_inr(question: str) -> float | None:
    """Extract the most likely INR purchase amount mentioned in the user's question."""
    currency_match = re.search(
        r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\s*(k)?\b",
        question,
        flags=re.IGNORECASE,
    )
    if currency_match:
        val = float(currency_match.group(1).replace(",", ""))
        return val * 1000.0 if currency_match.group(2) else val

    k_match = re.search(r"\b(\d+(?:\.\d+)?)\s*k\b", question, flags=re.IGNORECASE)
    if k_match:
        return float(k_match.group(1)) * 1000.0

    # Fallback: standalone number (excluding years and time/percentage units)
    for match in re.finditer(
        r"\b(\d[\d,]*(?:\.\d+)?)\b(?!\s*(?:days?|months?|weeks?|years?|x|%|percent)\b)",
        question,
        flags=re.IGNORECASE,
    ):
        val = float(match.group(1).replace(",", ""))
        if val >= 10 and val not in {2024, 2025, 2026, 2027, 2028, 2029}:
            return val
    return None


def _fmt_inr(amount: float) -> str:
    """Format a numeric value as ₹X,XXX."""
    sign = "-" if amount < 0 else ""
    return f"{sign}₹{abs(amount):,.0f}"


def _affordability_reply(amount: float, summary: dict[str, Any]) -> list[str]:
    """Build grounded affordability verdict, balance impact, and trade-off bullets."""
    forecast = summary.get("forecast", {})
    curr_bal = float(forecast.get("current_balance", 0.0))
    proj_eom = float(forecast.get("projected_eom_balance", 0.0))
    risk = str(forecast.get("risk_status", "Caution"))
    days_left = max(0, int(forecast.get("days_in_month", 30)) - int(forecast.get("days_elapsed", 0)))
    sub_burn = float(summary.get("subscription_burn", 0.0))
    subs = summary.get("subscriptions", [])
    top_cats = summary.get("top_3_categories", [])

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

    lines = [verdict, "", f"- **Impact:** {detail}"]
    if top_cats:
        top_cat = top_cats[0]
        lines.append(
            f"- **Where to save (Trade-off):** Your highest spend this month is **{top_cat['category']}** "
            f"({_fmt_inr(top_cat['amount_inr'])}, {top_cat['share_pct']}% of monthly spend)."
        )
    if sub_burn > 0:
        top_sub_note = (
            f" (largest: **{subs[0]['merchant']}** at {_fmt_inr(subs[0]['amount_inr'])}/mo)"
            if subs
            else ""
        )
        lines.append(
            f"- **Fixed commitments:** You carry {_fmt_inr(sub_burn)}/month across "
            f"{len(subs)} recurring subscriptions{top_sub_note}."
        )
    if after_eom < 5000 and subs:
        trim_hint = f" or trimming **{top_cats[0]['category']}**" if top_cats else ""
        lines.append(
            f"- **Actionable trade-off:** Pausing **{subs[0]['merchant']}** "
            f"({_fmt_inr(subs[0]['amount_inr'])}/mo){trim_hint} "
            "would give your month-end cushion more breathing room."
        )
    return lines


def _rule_based_coach(question: str, summary: dict[str, Any]) -> str:
    """Deterministic, summary-grounded coach response when Gemini API is unavailable."""
    forecast = summary.get("forecast", {})
    curr_bal = float(forecast.get("current_balance", 0.0))
    proj_eom = float(forecast.get("projected_eom_balance", 0.0))
    risk = str(forecast.get("risk_status", "Caution"))
    days_left = max(0, int(forecast.get("days_in_month", 30)) - int(forecast.get("days_elapsed", 0)))
    daily_burn = float(forecast.get("daily_burn_rate", 0.0))
    month_spend = float(summary.get("total_monthly_spend", forecast.get("month_spend_so_far", 0.0)))
    avg_spend = float(summary.get("average_monthly_spend", 0.0))
    sub_burn = float(summary.get("subscription_burn", 0.0))
    subs = summary.get("subscriptions", [])
    top_cats = summary.get("top_3_categories", [])
    anomalies = summary.get("recent_anomalies", [])
    anomaly_count = int(summary.get("anomaly_count", len(anomalies)))

    q_lower = question.lower()
    amount = _extract_amount_inr(question)
    matched_sub = next((s for s in subs if s["merchant"].lower() in q_lower), None)

    category_keywords = {
        "Food": ("food", "swiggy", "zomato", "chai", "kirana", "eat", "dining", "meal"),
        "Shopping": ("shopping", "amazon", "blinkit", "clothes", "sneaker", "shoes"),
        "Travel": ("travel", "uber", "ola", "cab", "auto", "ride", "commute"),
        "Entertainment": ("entertainment", "bookmyshow", "movie", "movies"),
        "Utilities": ("utilities", "jio", "wifi", "internet", "recharge", "bill"),
        "Subscriptions": ("subscriptions", "netflix", "spotify", "gym", "cult", "youtube"),
    }

    lines: list[str] = []

    if amount is not None:
        lines = _affordability_reply(amount, summary)
    elif matched_sub is not None:
        sub_amt = float(matched_sub["amount_inr"])
        improved_eom = proj_eom + sub_amt
        lines = [
            f"**Subscription Check — {matched_sub['merchant']}:**",
            "",
            f"- **Current Charge:** {_fmt_inr(sub_amt)}/month via {matched_sub['payment_mode']} ({matched_sub['category']}).",
            f"- **Impact if Cancelled:** Your monthly subscription burn drops from {_fmt_inr(sub_burn)} to {_fmt_inr(max(0.0, sub_burn - sub_amt))}, lifting your projected month-end balance from {_fmt_inr(proj_eom)} to **{_fmt_inr(improved_eom)}**.",
        ]
    elif any(kw in q_lower for kw in ("sub", "recurring", "autopay", "auto-pay", "burn", "cancel")):
        lines = [
            f"You have **{len(subs)} active recurring subscriptions** totaling **{_fmt_inr(sub_burn)}/month**:",
            "",
        ]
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
    elif any(kw in q_lower for kw in ("anomal", "spike", "unusual", "weird", "flag", "outlier", "big")):
        lines = [f"You have **{anomaly_count} anomalous high-spend spike(s)** flagged:"]
        lines.append("")
        for anom in anomalies[:5]:
            lines.append(
                f"- **{anom['merchant']}** ({anom['category']}): **{_fmt_inr(anom['amount_inr'])}** on {anom['date']} — {anom['reason']}."
            )
        if not anomalies:
            lines.append("- No unusual one-off overspending spikes were detected.")
    elif any(
        kw in q_lower
        for kw in ("balance", "forecast", "month-end", "month end", "daily", "left", "remaining", "risk", "crunch", "run out", "survive")
    ):
        safe_daily = max(0.0, (curr_bal - 1000.0) / max(days_left, 1)) if days_left > 0 else curr_bal
        lines = [
            f"**Balance & Cashflow Forecast ({risk}):**",
            "",
            f"- **Current Balance:** {_fmt_inr(curr_bal)} (spent {_fmt_inr(month_spend)} so far this month).",
            f"- **Projected Month-End Balance:** **{_fmt_inr(proj_eom)}** with **{days_left} day(s)** remaining at your current burn rate of **{_fmt_inr(daily_burn)}/day**.",
            f"- **Safe Daily Budget:** Aim to keep daily discretionary spend under **{_fmt_inr(safe_daily)}/day** to protect a ₹1,000+ month-end buffer.",
        ]
    elif any(kw in q_lower for kws in category_keywords.values() for kw in kws):
        matched_cat = next(
            cat for cat, kws in category_keywords.items() if any(kw in q_lower for kw in kws)
        )
        cat_info = next((c for c in top_cats if c["category"].lower() == matched_cat.lower()), None)
        if cat_info:
            lines = [
                f"**{matched_cat} Spending Snapshot:**",
                "",
                f"- **{matched_cat}** is one of your top 3 expenses this month at **{_fmt_inr(cat_info['amount_inr'])}** ({cat_info['share_pct']}% of this month's spend).",
                f"- **20% Trim Potential:** Cutting {matched_cat} by 20% saves ~**{_fmt_inr(cat_info['amount_inr'] * 0.2)}** toward your {_fmt_inr(proj_eom)} month-end forecast.",
            ]
        else:
            top_str = ", ".join(f"{c['category']} ({_fmt_inr(c['amount_inr'])})" for c in top_cats) or "N/A"
            lines = [
                f"**{matched_cat}** is not in your top 3 spending categories this month.",
                "",
                f"- **Top 3 Categories Instead:** {top_str}.",
                f"- **Month-End Forecast:** {_fmt_inr(proj_eom)} (**{risk}**).",
            ]
    elif any(kw in q_lower for kw in ("save", "saving", "cut", "reduce", "tip", "advice", "improve", "budget")):
        lines = [f"**Top Actionable Ways to Boost Your {_fmt_inr(proj_eom)} Forecast ({risk}):**", ""]
        if top_cats:
            top_cat = top_cats[0]
            lines.append(
                f"- **Trim {top_cat['category']} by 15%:** Saves ~**{_fmt_inr(top_cat['amount_inr'] * 0.15)}** from your largest category ({_fmt_inr(top_cat['amount_inr'])})."
            )
        if subs:
            lines.append(
                f"- **Audit {subs[0]['merchant']}:** Pausing your largest recurring charge frees **{_fmt_inr(subs[0]['amount_inr'])}/mo**."
            )
        if anomalies:
            lines.append(
                f"- **Curb One-Off Spikes:** Avoiding spikes like {anomalies[0]['merchant']} ({_fmt_inr(anomalies[0]['amount_inr'])}) keeps your daily burn below {_fmt_inr(daily_burn)}/day."
            )
    elif any(kw in q_lower for kw in ("overspend", "most", "where", "categor", "breakdown", "spending")):
        lines = [f"**Where Your Money Is Going ({risk}):**", ""]
        if top_cats:
            for c in top_cats:
                lines.append(
                    f"- **{c['category']}:** {_fmt_inr(c['amount_inr'])} ({c['share_pct']}% of this month's spend)"
                )
        if avg_spend > 0:
            lines.append(
                f"- **Monthly Pace:** {_fmt_inr(month_spend)} spent this month vs. {_fmt_inr(avg_spend)} monthly average."
            )
        if anomalies:
            top_anom = anomalies[0]
            lines.append(
                f"- **Biggest Recent Spike:** {top_anom['merchant']} for {_fmt_inr(top_anom['amount_inr'])} ({top_anom['reason']})."
            )
    else:
        lines = [
            f"I'm running in **Offline Rule-Based Mode** (no Gemini API key set), so I can answer specific questions grounded in your analytics (**{_fmt_inr(curr_bal)}** current balance, **{_fmt_inr(proj_eom)}** projected month-end — **{risk}**).",
            "",
            "- **Try asking:** *\"Can I afford ₹2,500 headphones?\"*, *\"What is my safe daily budget?\"*, *\"How much am I spending on Food?\"*, *\"Which subscriptions can I cancel?\"*, or *\"Show my spending spikes.\"*",
            "- **Tip:** Paste a `GEMINI_API_KEY` in the sidebar for full conversational answers to open-ended questions.",
        ]

    lines.append("")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def _format_chat_history(chat_history: list[dict[str, str]] | None, max_turns: int = 6) -> str:
    """Format recent chat turns into a compact text block for prompt context."""
    if not chat_history:
        return ""
    recent = chat_history[-max_turns:]
    formatted = []
    for msg in recent:
        role = str(msg.get("role", "user")).strip().capitalize()
        content = str(msg.get("content", "")).strip()
        if content:
            formatted.append(f"{role}: {content}")
    return "\n".join(formatted)


def ask_ai_coach(
    question: str,
    spending_summary: dict[str, Any],
    api_key: str | None = None,
    chat_history: list[dict[str, str]] | None = None,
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
        history_block = _format_chat_history(chat_history)
        history_section = (
            f"Recent Conversation:\n{history_block}\n\n" if history_block else ""
        )
        prompt = (
            "User's Financial Summary JSON:\n"
            f"```json\n{json.dumps(spending_summary, indent=2)}\n```\n\n"
            f"{history_section}"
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
