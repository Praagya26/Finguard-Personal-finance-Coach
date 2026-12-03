"""FinGuard — AI Subscription & Overspending Coach (Streamlit UI)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ai_coach import ask_ai_coach
from generate_data import DEFAULT_DATA_PATH, ensure_sample_data, generate_sample_data
from ml_engine import (
    detect_anomalies,
    detect_subscriptions,
    get_spending_summary,
    predict_month_end_balance,
)

REQUIRED_COLUMNS = {
    "date",
    "merchant",
    "category",
    "amount_inr",
    "payment_mode",
    "balance_after_txn",
}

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
        border: 1px solid rgba(120, 130, 150, 0.2);
        border-left: 4px solid #6366f1;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .alert-card-anom {
        border-left-color: #ef4444;
    }
    .alert-title {
        font-weight: 600;
        font-size: 0.96rem;
        margin-bottom: 3px;
    }
    .alert-meta {
        font-size: 0.82rem;
        opacity: 0.8;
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


@st.cache_data(show_spinner=False)
def load_demo_dataframe(data_path_str: str) -> pd.DataFrame:
    """Load the demo CSV, auto-generating it if missing."""
    path = Path(data_path_str)
    ensure_sample_data(path)
    return pd.read_csv(path)


def main() -> None:
    """Render the FinGuard Streamlit dashboard."""
    # Ensure demo dataset exists on first boot
    ensure_sample_data(DEFAULT_DATA_PATH)

    if "data_source" not in st.session_state:
        st.session_state["data_source"] = "demo"
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # Sidebar controls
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

        st.subheader("Data Source")
        if st.button("Load Demo Indian Student Data", use_container_width=True, type="primary"):
            generate_sample_data(DEFAULT_DATA_PATH)
            load_demo_dataframe.clear()
            st.session_state["data_source"] = "demo"
            st.session_state["chat_history"] = []
            st.rerun()

        uploaded_file = st.file_uploader(
            "Or upload your UPI/Bank CSV",
            type=["csv"],
            help="Required columns: date, merchant, category, amount_inr, payment_mode, balance_after_txn",
        )

        if uploaded_file is not None:
            st.session_state["data_source"] = "upload"

        with st.expander("Expected CSV Format"):
            st.code(
                "date,merchant,category,amount_inr,payment_mode,balance_after_txn",
                language="text",
            )

    # Load selected dataset
    df: pd.DataFrame
    if st.session_state.get("data_source") == "upload" and uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
            missing = REQUIRED_COLUMNS - set(uploaded_df.columns)
            if missing:
                st.error(
                    f"Uploaded CSV is missing required column(s): {', '.join(sorted(missing))}. "
                    "Falling back to Demo Indian Student Data."
                )
                df = load_demo_dataframe(str(DEFAULT_DATA_PATH))
            else:
                df = uploaded_df
        except Exception as exc:
            st.error(f"Could not parse uploaded CSV ({exc}). Showing Demo Data instead.")
            df = load_demo_dataframe(str(DEFAULT_DATA_PATH))
    else:
        df = load_demo_dataframe(str(DEFAULT_DATA_PATH))

    # Run ML analytics
    forecast = predict_month_end_balance(df)
    subs_info = detect_subscriptions(df)
    anomalies_df = detect_anomalies(df)
    summary = get_spending_summary(df)

    # Header
    st.markdown("## 🛡️ FinGuard — AI Subscription & Overspending Coach")
    st.caption(
        f"Active Month: **{forecast['current_month']}** | "
        f"Transactions Analyzed: **{len(df)}** | "
        f"Daily Burn Rate: **{fmt_inr(forecast['daily_burn_rate'])}/day**"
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
                <div class="kpi-value">{fmt_inr(subs_info['total_monthly_burn'])}</div>
                <div class="kpi-sub">{subs_info['subscription_count']} recurring charges detected</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        anom_total = float(anomalies_df["amount_inr"].sum()) if not anomalies_df.empty else 0.0
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Anomalies Flagged</div>
                <div class="kpi-value">{len(anomalies_df)} Spikes</div>
                <div class="kpi-sub">Total spike spend: {fmt_inr(anom_total)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Interactive Plotly Charts
    chart_df = df.copy()
    chart_df["date"] = pd.to_datetime(chart_df["date"], errors="coerce")
    chart_df["amount_inr"] = pd.to_numeric(chart_df["amount_inr"], errors="coerce")
    chart_df["balance_after_txn"] = pd.to_numeric(chart_df["balance_after_txn"], errors="coerce")
    chart_df = chart_df.dropna(subset=["date", "amount_inr", "balance_after_txn"]).sort_values("date")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Category-wise Spend Breakdown")
        cat_df = (
            chart_df.groupby("category", as_index=False)["amount_inr"]
            .sum()
            .sort_values("amount_inr", ascending=False)
        )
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

    with col_right:
        st.subheader("Daily Balance Trend & Forecast")
        daily_bal = (
            chart_df.groupby(chart_df["date"].dt.date, as_index=False)
            .agg(balance_after_txn=("balance_after_txn", "last"))
        )
        daily_bal["date"] = pd.to_datetime(daily_bal["date"])

        fig_bal = go.Figure()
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

        # Add month-end projection marker if days remain in the active month
        if not daily_bal.empty and forecast["days_elapsed"] < forecast["days_in_month"]:
            last_dt = daily_bal["date"].iloc[-1]
            eom_dt = last_dt + pd.Timedelta(days=forecast["days_in_month"] - forecast["days_elapsed"])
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

    # Alerts Section
    st.divider()
    st.subheader("Smart Alerts: Hidden Subscriptions & Overspending Spikes")
    alert_left, alert_right = st.columns(2)

    with alert_left:
        st.markdown(f"**Detected Recurring Subscriptions ({subs_info['subscription_count']})**")
        if subs_info["subscriptions"]:
            for sub in subs_info["subscriptions"]:
                st.markdown(
                    f"""
                    <div class="alert-card">
                        <div class="alert-title">🔁 {sub['merchant']} — {fmt_inr(sub['amount_inr'])}/mo</div>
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
        st.markdown(f"**Anomalous High-Spend Alerts ({len(anomalies_df)})**")
        if not anomalies_df.empty:
            for _, row in anomalies_df.head(6).iterrows():
                st.markdown(
                    f"""
                    <div class="alert-card alert-card-anom">
                        <div class="alert-title">⚠️ {row['merchant']} — {fmt_inr(float(row['amount_inr']))}</div>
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
        "Can I afford a ₹3,500 sneaker this week?",
        "Which subscriptions should I review or cancel?",
        "Where am I overspending the most this month?",
    ]
    selected_quick: str | None = None
    for idx, q_text in enumerate(quick_prompts):
        if quick_cols[idx].button(q_text, use_container_width=True, key=f"quick_{idx}"):
            selected_quick = q_text

    # Display chat history
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("provider"):
                st.caption(f"Answered via: {msg['provider']}")

    user_input = st.chat_input("Ask FinGuard (e.g., Can I afford a ₹3,500 sneaker this week?)")
    prompt_to_run = selected_quick or user_input

    if prompt_to_run:
        st.session_state["chat_history"].append({"role": "user", "content": prompt_to_run})
        with st.chat_message("user"):
            st.markdown(prompt_to_run)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing your ₹ cashflow..."):
                result = ask_ai_coach(prompt_to_run, summary, api_key=api_key)
            st.markdown(result["reply"])
            st.caption(f"Answered via: {result['provider']}")

        st.session_state["chat_history"].append(
            {"role": "assistant", "content": result["reply"], "provider": result["provider"]}
        )


if __name__ == "__main__":
    main()
