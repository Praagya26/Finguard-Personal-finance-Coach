"""Machine Learning & analytics engine for FinGuard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, coerce types, and sort a transactions DataFrame chronologically."""
    if df is None or df.empty:
        return pd.DataFrame(
            columns=["date", "merchant", "category", "amount_inr", "payment_mode", "balance_after_txn"]
        )

    cleaned = df.copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned["amount_inr"] = pd.to_numeric(cleaned["amount_inr"], errors="coerce")
    cleaned["balance_after_txn"] = pd.to_numeric(cleaned["balance_after_txn"], errors="coerce")
    cleaned = cleaned.dropna(subset=["date", "amount_inr", "balance_after_txn"])
    cleaned["merchant"] = cleaned["merchant"].astype(str).str.strip()
    cleaned["category"] = cleaned["category"].astype(str).str.strip()
    cleaned["payment_mode"] = cleaned["payment_mode"].astype(str).str.strip()
    cleaned = cleaned.sort_values("date", kind="mergesort").reset_index(drop=True)
    return cleaned


def _classify_risk(projected_balance: float) -> str:
    """Classify month-end balance into Safe, Caution, or Cash-Crunch Risk."""
    if projected_balance < 1000.0:
        return "Cash-Crunch Risk"
    if projected_balance < 5000.0:
        return "Caution"
    return "Safe"


def predict_month_end_balance(df: pd.DataFrame) -> dict[str, Any]:
    """Forecast projected End-of-Month balance using Scikit-Learn LinearRegression on daily cumulative spend."""
    cleaned = _prepare_df(df)
    if cleaned.empty:
        return {
            "current_balance": 0.0,
            "projected_eom_balance": 0.0,
            "risk_status": "Cash-Crunch Risk",
            "current_month": "N/A",
            "month_spend_so_far": 0.0,
            "projected_month_total_spend": 0.0,
            "projected_remaining_spend": 0.0,
            "days_elapsed": 0,
            "days_in_month": 30,
            "daily_burn_rate": 0.0,
        }

    cleaned["year_month"] = cleaned["date"].dt.to_period("M")
    latest_period = cleaned["year_month"].max()
    latest_date = cleaned["date"].max()
    days_in_month = int(latest_date.days_in_month)
    days_elapsed = int(latest_date.day)

    current_month_df = cleaned[cleaned["year_month"] == latest_period].copy()
    current_balance = float(cleaned["balance_after_txn"].iloc[-1])
    month_spend_so_far = float(current_month_df["amount_inr"].sum())

    # Build daily cumulative spend curve for the active month
    daily_spend = (
        current_month_df.groupby(current_month_df["date"].dt.day)["amount_inr"]
        .sum()
        .sort_index()
    )
    cum_spend = daily_spend.cumsum()

    if len(cum_spend) >= 4:
        X = cum_spend.index.to_numpy(dtype=float).reshape(-1, 1)
        y = cum_spend.to_numpy(dtype=float)
        model = LinearRegression()
        model.fit(X, y)
        slope = max(0.0, float(model.coef_[0]))
        predicted_eom_spend = max(month_spend_so_far, float(model.predict([[float(days_in_month)]])[0]))
    else:
        # Fallback across all historical months when current month has very few days
        hist_curves = []
        for _, grp in cleaned.groupby("year_month"):
            d_spend = grp.groupby(grp["date"].dt.day)["amount_inr"].sum().sort_index().cumsum()
            for day_num, val in d_spend.items():
                hist_curves.append((float(day_num), float(val)))
        if len(hist_curves) >= 2:
            arr = np.array(hist_curves)
            model = LinearRegression()
            model.fit(arr[:, [0]], arr[:, 1])
            slope = max(0.0, float(model.coef_[0]))
            remaining_days = max(0, days_in_month - days_elapsed)
            predicted_eom_spend = month_spend_so_far + slope * remaining_days
        else:
            slope = month_spend_so_far / max(days_elapsed, 1)
            predicted_eom_spend = slope * days_in_month

    projected_remaining_spend = max(0.0, round(predicted_eom_spend - month_spend_so_far, 2))
    projected_eom_balance = round(current_balance - projected_remaining_spend, 2)
    risk_status = _classify_risk(projected_eom_balance)

    return {
        "current_balance": round(current_balance, 2),
        "projected_eom_balance": projected_eom_balance,
        "risk_status": risk_status,
        "current_month": str(latest_period),
        "month_spend_so_far": round(month_spend_so_far, 2),
        "projected_month_total_spend": round(predicted_eom_spend, 2),
        "projected_remaining_spend": projected_remaining_spend,
        "days_elapsed": days_elapsed,
        "days_in_month": days_in_month,
        "daily_burn_rate": round(slope, 2),
    }


def detect_subscriptions(df: pd.DataFrame) -> dict[str, Any]:
    """Identify recurring monthly merchants with consistent amounts and compute monthly burn."""
    cleaned = _prepare_df(df)
    if cleaned.empty:
        return {"subscriptions": [], "total_monthly_burn": 0.0, "subscription_count": 0}

    cleaned["year_month"] = cleaned["date"].dt.to_period("M")
    total_months = max(1, int(cleaned["year_month"].nunique()))
    min_months_required = 2 if total_months >= 2 else 1

    subscriptions: list[dict[str, Any]] = []
    for merchant, grp in cleaned.groupby("merchant"):
        distinct_months = int(grp["year_month"].nunique())
        if distinct_months < min_months_required or len(grp) < 2:
            continue

        txns_per_month = len(grp) / distinct_months
        if txns_per_month > 1.5:
            continue

        mean_amt = float(grp["amount_inr"].mean())
        std_amt = float(grp["amount_inr"].std(ddof=0))
        if mean_amt <= 0 or (std_amt / mean_amt) > 0.12:
            continue

        dates_sorted = grp["date"].sort_values().drop_duplicates()
        if len(dates_sorted) < 2:
            continue
        gaps = dates_sorted.diff().dropna().dt.days
        avg_gap = float(gaps.mean())
        if not (20.0 <= avg_gap <= 40.0):
            continue

        subscriptions.append(
            {
                "merchant": str(merchant),
                "category": str(grp["category"].mode().iloc[0]),
                "amount_inr": round(mean_amt, 2),
                "occurrences": int(len(grp)),
                "avg_interval_days": round(avg_gap, 1),
                "payment_mode": str(grp["payment_mode"].mode().iloc[0]),
                "last_billed_date": dates_sorted.iloc[-1].strftime("%Y-%m-%d"),
            }
        )

    subscriptions.sort(key=lambda item: item["amount_inr"], reverse=True)
    total_burn = round(sum(item["amount_inr"] for item in subscriptions), 2)

    return {
        "subscriptions": subscriptions,
        "total_monthly_burn": total_burn,
        "subscription_count": len(subscriptions),
    }


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.02) -> pd.DataFrame:
    """Use Scikit-Learn IsolationForest to flag unusual one-off overspending spikes."""
    cleaned = _prepare_df(df)
    expected_cols = [
        "date",
        "merchant",
        "category",
        "amount_inr",
        "payment_mode",
        "anomaly_score",
        "reason",
    ]
    if len(cleaned) < 10:
        return pd.DataFrame(columns=expected_cols)

    # Exclude recurring subscription merchants so fixed monthly bills aren't flagged as spikes
    sub_merchants = {s["merchant"] for s in detect_subscriptions(cleaned)["subscriptions"]}
    candidate_df = cleaned[~cleaned["merchant"].isin(sub_merchants)].copy()
    if len(candidate_df) < 10:
        candidate_df = cleaned.copy()

    cat_medians = candidate_df.groupby("category")["amount_inr"].transform("median").clip(lower=1.0)
    overall_median = max(float(candidate_df["amount_inr"].median()), 1.0)
    candidate_df["cat_median"] = cat_medians
    candidate_df["cat_ratio"] = candidate_df["amount_inr"] / cat_medians
    candidate_df["overall_ratio"] = candidate_df["amount_inr"] / overall_median

    features = candidate_df[["amount_inr", "cat_ratio", "overall_ratio"]].to_numpy(dtype=float)
    iso = IsolationForest(contamination=contamination, random_state=42)
    preds = iso.fit_predict(features)
    scores = iso.decision_function(features)

    candidate_df["pred"] = preds
    candidate_df["anomaly_score"] = np.round(-scores, 4)

    high_spend_floor = float(candidate_df["amount_inr"].quantile(0.85))
    flagged = candidate_df[
        (candidate_df["pred"] == -1)
        & (candidate_df["amount_inr"] >= high_spend_floor)
        & (candidate_df["cat_ratio"] >= 3.5)
    ].copy()

    if flagged.empty:
        return pd.DataFrame(columns=expected_cols)

    flagged["reason"] = flagged.apply(
        lambda row: (
            f"{row['cat_ratio']:.1f}x above {row['category']} median "
            f"(₹{row['cat_median']:,.0f})"
        ),
        axis=1,
    )
    flagged["date"] = flagged["date"].dt.strftime("%Y-%m-%d")
    flagged = flagged.sort_values(["date", "amount_inr"], ascending=[False, False]).reset_index(
        drop=True
    )
    return flagged[expected_cols]


def get_spending_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Return a JSON-serializable summary of categories, monthly spend, subscriptions, and forecast."""
    cleaned = _prepare_df(df)
    forecast = predict_month_end_balance(cleaned)
    subs = detect_subscriptions(cleaned)
    anomalies_df = detect_anomalies(cleaned)

    if cleaned.empty:
        return {
            "forecast": forecast,
            "total_monthly_spend": 0.0,
            "average_monthly_spend": 0.0,
            "subscription_burn": 0.0,
            "subscription_count": 0,
            "subscriptions": [],
            "top_3_categories": [],
            "anomaly_count": 0,
            "recent_anomalies": [],
        }

    cleaned["year_month"] = cleaned["date"].dt.to_period("M")
    latest_period = cleaned["year_month"].max()
    current_month_df = cleaned[cleaned["year_month"] == latest_period]

    monthly_totals = cleaned.groupby("year_month")["amount_inr"].sum()
    avg_monthly_spend = float(monthly_totals.mean())
    current_month_spend = float(current_month_df["amount_inr"].sum())

    cat_totals = (
        current_month_df.groupby("category")["amount_inr"]
        .sum()
        .sort_values(ascending=False)
    )
    if cat_totals.empty:
        cat_totals = cleaned.groupby("category")["amount_inr"].sum().sort_values(ascending=False)

    denom = max(float(cat_totals.sum()), 1.0)
    top_3_categories = [
        {
            "category": str(cat),
            "amount_inr": round(float(amt), 2),
            "share_pct": round((float(amt) / denom) * 100.0, 1),
        }
        for cat, amt in cat_totals.head(3).items()
    ]

    recent_anomalies = [
        {
            "date": str(row["date"]),
            "merchant": str(row["merchant"]),
            "category": str(row["category"]),
            "amount_inr": round(float(row["amount_inr"]), 2),
            "reason": str(row["reason"]),
        }
        for _, row in anomalies_df.head(5).iterrows()
    ]

    return {
        "forecast": forecast,
        "total_monthly_spend": round(current_month_spend, 2),
        "average_monthly_spend": round(avg_monthly_spend, 2),
        "subscription_burn": subs["total_monthly_burn"],
        "subscription_count": subs["subscription_count"],
        "subscriptions": subs["subscriptions"],
        "top_3_categories": top_3_categories,
        "anomaly_count": int(len(anomalies_df)),
        "recent_anomalies": recent_anomalies,
    }
