"""FinGuard — AI Subscription & Overspending Coach (Streamlit UI)."""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend_client import (
    DEFAULT_API_URL,
    analyze_csv_text,
    check_backend_health,
    fetch_demo_analysis,
    request_coach_reply,
)

st.set_page_config(
    page_title="FinGuard — AI Subscription & Overspending Coach",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .kpi-card {
        background: rgba(120, 130, 150, 0.08);
        border: 1px solid rgba(120, 130, 150, 0.22);
        border-radius: 14px;
        padding: 16px 18px;
        min-height: 118px;
    }
    .kpi-label {
        font-size: 0.85rem;
        opacity: 0.78;
        margin-bottom: 6px;
        font-weight: 500;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        line-height: 1.2;
        margin-bottom: 6px;
    }
    .kpi-sub {
        font-size: 0.80rem;
        opacity: 0.78;
    }
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.2px;
    }
    .badge-safe { background: rgba(16, 185, 129, 0.18); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.4); }
    .badge-caution { background: rgba(245, 158, 11, 0.18); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.4); }
    .badge-risk { background: rgba(239, 68, 68, 0.18); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.4); }
    .alert-card {
        background: rgba(120, 130, 150, 0.07);
        border: 1px solid rgba(239, 68, 68, 0.25);
        border-left: 4px solid #f59e0b;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .alert-card-anom {
        border-left-color: #ef4444;
        background: rgba(239, 68, 68, 0.06);
    }
    .flag-pill {
        display: inline-block;
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        padding: 2px 7px;
        border-radius: 999px;
        margin-left: 6px;
        vertical-align: middle;
    }
    .flag-pill-sub { background: rgba(245, 158, 11, 0.18); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.45); }
    .flag-pill-anom { background: rgba(239, 68, 68, 0.2); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.45); }
    .alert-title {
        font-weight: 600;
        font-size: 0.96rem;
        margin-bottom: 3px;
    }
    .alert-meta {
        font-size: 0.82rem;
        opacity: 0.82;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_inr(val: float) -> str:
    """Format numeric INR amount cleanly."""
    sign = "-" if val < 0 else ""
    return f"{sign}₹{abs(val):,.0f}"


def risk_badge_html(status: str) -> str:
    """Return HTML badge corresponding to risk status."""
    if status == "Safe":
        cls = "badge-safe"
    elif status == "Caution":
        cls = "badge-caution"
    else:
        cls = "badge-risk"
    return f'<span class="badge {cls}">{status}</span>'


def main() -> None:
    """Render the FinGuard Streamlit dashboard backed by FastAPI."""
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "analysis" not in st.session_state:
        st.session_state["analysis"] = None
    if "analysis_transport" not in st.session_state:
        st.session_state["analysis_transport"] = "FastAPI"
    if "active_source_label" not in st.session_state:
        st.session_state["active_source_label"] = "Demo Persona (Indian Student)"
    if "uploaded_file_sig" not in st.session_state:
        st.session_state["uploaded_file_sig"] = None

    with st.sidebar:
        st.title("🛡️ FinGuard")
        st.caption("AI Subscription & Overspending Coach (INR / ₹)")
        st.divider()

        api_key = st.text_input(
            "Gemini API Key (Optional)",
            type="password",
            value=os.getenv("GEMINI_API_KEY", ""),
            help="Leave blank to use FinGuard's smart rule-based coach fallback.",
        )

        api_url = st.text_input(
            "FastAPI Backend URL",
            value=DEFAULT_API_URL,
            help="Set API_BASE_URL or point to your running FastAPI server.",
        ).strip() or DEFAULT_API_URL

        health = check_backend_health(api_url)
        if health["reachable"]:
            st.success(f"Backend: {health['mode']}")
        else:
            st.warning(f"Backend unreachable — using {health['mode']}")

        st.subheader("Data Source")
        if st.button("Load Demo Persona", use_container_width=True, type="primary"):
            demo_data, transport = fetch_demo_analysis(api_url=api_url, refresh=True)
            st.session_state["analysis"] = demo_data
            st.session_state["analysis_transport"] = transport
            st.session_state["active_source_label"] = "Demo Persona (Indian Student)"
            st.session_state["uploaded_file_sig"] = None
            st.session_state["chat_history"] = []
            st.rerun()

        uploaded_file = st.file_uploader(
            "Or upload your UPI/Bank CSV",
            type=["csv"],
            help="Required columns: date, merchant, category, amount_inr, payment_mode, balance_after_txn",
        )

        if uploaded_file is not None:
            file_sig = (uploaded_file.name, uploaded_file.size)
            if st.session_state["uploaded_file_sig"] != file_sig:
                try:
                    csv_text = uploaded_file.getvalue().decode("utf-8-sig")
                    uploaded_data, transport = analyze_csv_text(csv_text, api_url=api_url)
                    st.session_state["analysis"] = uploaded_data
                    st.session_state["analysis_transport"] = transport
                    st.session_state["active_source_label"] = uploaded_file.name
                    st.session_state["uploaded_file_sig"] = file_sig
                    st.session_state["chat_history"] = []
                except UnicodeDecodeError:
                    st.error("Uploaded CSV must be UTF-8 encoded. Showing previous dataset.")
                except ValueError as exc:
                    st.error(f"{exc}. Falling back to Demo Persona.")
                    demo_data, transport = fetch_demo_analysis(api_url=api_url, refresh=False)
                    st.session_state["analysis"] = demo_data
                    st.session_state["analysis_transport"] = transport
                    st.session_state["active_source_label"] = "Demo Persona (Indian Student)"
                    st.session_state["uploaded_file_sig"] = file_sig

        with st.expander("Expected CSV Format"):
            st.code(
                "date,merchant,category,amount_inr,payment_mode,balance_after_txn",
                language="text",
            )

    # Initial bootstrap load
    if st.session_state["analysis"] is None:
        demo_data, transport = fetch_demo_analysis(api_url=api_url, refresh=False)
        st.session_state["analysis"] = demo_data
        st.session_state["analysis_transport"] = transport

    analysis = st.session_state["analysis"]
    summary = analysis["summary"]
    forecast = summary["forecast"]
    subs = summary["subscriptions"]
    anomalies = analysis["anomalies"]
    charts = analysis["charts"]

    # Header
    st.markdown("## 🛡️ FinGuard — AI Subscription & Overspending Coach")
    st.caption(
        f"Source: **{st.session_state['active_source_label']}** | "
        f"Active Month: **{forecast['current_month']}** | "
        f"Transactions Analyzed: **{analysis['transaction_count']}** | "
        f"Daily Burn Rate: **{fmt_inr(forecast['daily_burn_rate'])}/day** | "
        f"Via: **{st.session_state['analysis_transport']}**"
    )

    # Top KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Current Balance</div>
                <div class="kpi-value">{fmt_inr(forecast['current_balance'])}</div>
                <div class="kpi-sub">Spent this month: {fmt_inr(forecast['month_spend_so_far'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        badge = risk_badge_html(forecast["risk_status"])
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Projected Month-End Balance</div>
                <div class="kpi-value">{fmt_inr(forecast['projected_eom_balance'])}</div>
                <div class="kpi-sub">{badge}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Monthly Subscription Burn</div>
                <div class="kpi-value">{fmt_inr(summary['subscription_burn'])}</div>
                <div class="kpi-sub">{summary['subscription_count']} recurring charges detected</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        anom_total = sum(float(item["amount_inr"]) for item in anomalies)
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Anomalies Flagged</div>
                <div class="kpi-value">{len(anomalies)} Spikes</div>
                <div class="kpi-sub">Total spike spend: {fmt_inr(anom_total)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Interactive Plotly Charts
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Category-wise Spend Breakdown")
        cat_df = pd.DataFrame(charts.get("category_breakdown", []))
        if not cat_df.empty:
            fig_cat = px.pie(
                cat_df,
                names="category",
                values="amount_inr",
                hole=0.52,
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_cat.update_traces(
                textposition="inside",
                textinfo="percent+label",
                hovertemplate="<b>%{label}</b><br>Spend: ₹%{value:,.0f} (%{percent})<extra></extra>",
            )
            fig_cat.update_layout(
                margin=dict(t=15, b=15, l=10, r=10),
                height=360,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("No category spending data available.")

    with col_right:
        st.subheader("Daily Balance Trend & Forecast")
        daily_bal = pd.DataFrame(charts.get("daily_balance", []))
        fig_bal = go.Figure()
        if not daily_bal.empty:
            daily_bal["date"] = pd.to_datetime(daily_bal["date"])
            fig_bal.add_trace(
                go.Scatter(
                    x=daily_bal["date"],
                    y=daily_bal["balance_after_txn"],
                    mode="lines",
                    name="Daily Closing Balance",
                    line=dict(color="#6366f1", width=2.4),
                    fill="tozeroy",
                    fillcolor="rgba(99, 102, 241, 0.12)",
                    hovertemplate="%{x|%d %b %Y}<br>Balance: ₹%{y:,.0f}<extra></extra>",
                )
            )

            if forecast["days_elapsed"] < forecast["days_in_month"]:
                last_dt = daily_bal["date"].iloc[-1]
                eom_dt = last_dt + pd.Timedelta(
                    days=forecast["days_in_month"] - forecast["days_elapsed"]
                )
                fig_bal.add_trace(
                    go.Scatter(
                        x=[last_dt, eom_dt],
                        y=[forecast["current_balance"], forecast["projected_eom_balance"]],
                        mode="lines+markers",
                        name="Projected Month-End",
                        line=dict(color="#f59e0b", width=2.5, dash="dash"),
                        marker=dict(size=8),
                        hovertemplate="%{x|%d %b %Y}<br>Projected: ₹%{y:,.0f}<extra></extra>",
                    )
                )

        fig_bal.update_layout(
            margin=dict(t=15, b=15, l=10, r=10),
            height=360,
            xaxis_title=None,
            yaxis_title="Balance (₹)",
            yaxis_tickprefix="₹",
            legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_bal, use_container_width=True)

    # Red-Flag Alerts Section
    st.divider()
    st.subheader("🚨 Red Flags: Hidden Subscriptions & Overspending Spikes")
    alert_left, alert_right = st.columns(2)

    with alert_left:
        st.markdown(f"**Detected Recurring Subscriptions ({summary['subscription_count']})**")
        if subs:
            for sub in subs:
                st.markdown(
                    f"""
                    <div class="alert-card">
                        <div class="alert-title">
                            🔁 {sub['merchant']} — {fmt_inr(sub['amount_inr'])}/mo
                            <span class="flag-pill flag-pill-sub">Recurring Burn</span>
                        </div>
                        <div class="alert-meta">
                            Category: {sub['category']} · Mode: {sub['payment_mode']} ·
                            Billed {sub['occurrences']}x (every ~{sub['avg_interval_days']}d)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No recurring monthly subscriptions detected yet.")

    with alert_right:
        st.markdown(f"**Anomalous High-Spend Alerts ({len(anomalies)})**")
        if anomalies:
            for row in anomalies[:6]:
                st.markdown(
                    f"""
                    <div class="alert-card alert-card-anom">
                        <div class="alert-title">
                            🚨 {row['merchant']} — {fmt_inr(float(row['amount_inr']))}
                            <span class="flag-pill flag-pill-anom">Red Flag</span>
                        </div>
                        <div class="alert-meta">
                            {row['date']} · {row['category']} ({row['payment_mode']}) · {row['reason']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.success("No unusual overspending spikes detected in this period.")

    # "Can I Afford This?" AI Coach Chat Box
    st.divider()
    st.subheader('💬 "Can I Afford This?" — FinGuard AI Coach')
    st.caption(
        "Ask about a purchase, subscription cut, or monthly budget. Responses are grounded strictly in your ML analytics."
    )

    quick_cols = st.columns(3)
    quick_prompts = [
        "Can I buy ₹3,500 sneakers this week?",
        "Which subscriptions should I review or cancel?",
        "Where am I overspending the most this month?",
    ]
    selected_quick: str | None = None
    for idx, q_text in enumerate(quick_prompts):
        if quick_cols[idx].button(q_text, use_container_width=True, key=f"quick_{idx}"):
            selected_quick = q_text

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("provider"):
                via = f" ({msg['transport']})" if msg.get("transport") else ""
                st.caption(f"Answered via: {msg['provider']}{via}")

    user_input = st.chat_input("Ask FinGuard (e.g., Can I buy ₹3,500 sneakers this week?)")
    prompt_to_run = selected_quick or user_input

    if prompt_to_run:
        prior_history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["chat_history"]
        ]
        st.session_state["chat_history"].append({"role": "user", "content": prompt_to_run})
        with st.chat_message("user"):
            st.markdown(prompt_to_run)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing your ₹ cashflow..."):
                result, transport = request_coach_reply(
                    question=prompt_to_run,
                    spending_summary=summary,
                    chat_history=prior_history,
                    api_key=api_key,
                    api_url=api_url,
                )
            st.markdown(result["reply"])
            st.caption(f"Answered via: {result['provider']} ({transport})")

        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "content": result["reply"],
                "provider": result["provider"],
                "transport": transport,
            }
        )


if __name__ == "__main__":
    main()
