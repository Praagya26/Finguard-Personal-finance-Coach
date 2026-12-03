"""Synthetic Indian UPI & card transaction generator for FinGuard."""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "sample_upi_transactions.csv"

# Fixed monthly recurring subscriptions (merchant, category, amount_inr, payment_mode, billing_day)
RECURRING_SUBSCRIPTIONS = [
    ("Netflix", "Subscriptions", 649.0, "Auto-Pay", 4),
    ("Spotify", "Subscriptions", 119.0, "Auto-Pay", 9),
    ("Cult.fit Gym", "Subscriptions", 1500.0, "Auto-Pay", 2),
    ("YouTube Premium", "Subscriptions", 149.0, "Auto-Pay", 14),
    ("Jio Fiber", "Utilities", 499.0, "Auto-Pay", 18),
]

# Typical daily discretionary merchants: (merchant, category, min_inr, max_inr, weight, payment_modes)
DAILY_MERCHANTS = [
    ("Local Chai/Kirana", "Food", 20, 180, 0.24, ["UPI"]),
    ("Swiggy", "Food", 140, 480, 0.16, ["UPI", "Debit Card"]),
    ("Zomato", "Food", 150, 520, 0.14, ["UPI", "Debit Card"]),
    ("Blinkit", "Shopping", 120, 650, 0.12, ["UPI"]),
    ("Uber", "Travel", 85, 380, 0.09, ["UPI"]),
    ("Ola", "Travel", 75, 340, 0.08, ["UPI"]),
    ("Amazon", "Shopping", 250, 1450, 0.07, ["UPI", "Debit Card"]),
    ("Jio", "Utilities", 149, 299, 0.03, ["UPI"]),
    ("BookMyShow", "Entertainment", 220, 680, 0.07, ["UPI", "Debit Card"]),
]


def _resolve_date_window(reference_date: date | None = None) -> tuple[date, date]:
    """Return a ~6-month window ending mid-to-late in the latest month for meaningful forecasting."""
    ref = reference_date or date.today()
    if ref.day >= 15:
        end_date = ref
    else:
        first_of_month = ref.replace(day=1)
        prev_month_last = first_of_month - timedelta(days=1)
        end_date = prev_month_last.replace(day=min(21, prev_month_last.day))
    start_date = end_date - timedelta(days=179)
    return start_date, end_date


def generate_sample_data(
    output_path: str | Path = DEFAULT_DATA_PATH,
    seed: int = 42,
    reference_date: date | None = None,
) -> pd.DataFrame:
    """Generate ~600 rows of realistic 6-month Indian UPI/card transactions and save to CSV."""
    rng = np.random.default_rng(seed)
    start_date, end_date = _resolve_date_window(reference_date)

    weights = np.array([m[4] for m in DAILY_MERCHANTS], dtype=float)
    weights /= weights.sum()

    rows: list[dict] = []
    current_day = start_date

    # Collect unique (year, month) pairs in the window for monthly subscriptions and anomalies
    months_seen: list[tuple[int, int]] = []
    while current_day <= end_date:
        ym = (current_day.year, current_day.month)
        if ym not in months_seen:
            months_seen.append(ym)

        # 2 to 4 daily transactions (~3.1 avg -> ~560 + ~30 subscriptions/anomalies ≈ 590-610 rows)
        num_txns = int(rng.choice([2, 3, 4], p=[0.25, 0.45, 0.30]))
        chosen_indices = rng.choice(len(DAILY_MERCHANTS), size=num_txns, replace=True, p=weights)

        for idx in chosen_indices:
            merchant, category, low, high, _, modes = DAILY_MERCHANTS[int(idx)]
            # Round to realistic INR figures (nearest 5 or 10 for larger amounts)
            raw_amt = float(rng.uniform(low, high))
            if raw_amt < 100:
                amount = float(round(raw_amt / 5) * 5)
            else:
                amount = float(round(raw_amt / 10) * 10)
            amount = max(15.0, amount)
            mode = str(rng.choice(modes))
            rows.append(
                {
                    "date": current_day.isoformat(),
                    "merchant": merchant,
                    "category": category,
                    "amount_inr": round(amount, 2),
                    "payment_mode": mode,
                }
            )
        current_day += timedelta(days=1)

    # Inject fixed monthly recurring subscriptions
    for year, month in months_seen:
        for merchant, category, amount, mode, billing_day in RECURRING_SUBSCRIPTIONS:
            try:
                sub_date = date(year, month, billing_day)
            except ValueError:
                continue
            if start_date <= sub_date <= end_date:
                rows.append(
                    {
                        "date": sub_date.isoformat(),
                        "merchant": merchant,
                        "category": category,
                        "amount_inr": float(amount),
                        "payment_mode": mode,
                    }
                )

    # Inject sudden high-spend anomalies across the 6 months (including recent month)
    anomaly_specs = [
        (0.15, "Amazon", "Shopping", 7499.0, "Debit Card"),
        (0.32, "Zomato", "Food", 3250.0, "UPI"),
        (0.50, "Uber", "Travel", 2480.0, "UPI"),
        (0.68, "BookMyShow", "Entertainment", 4200.0, "Debit Card"),
        (0.84, "Amazon", "Shopping", 6890.0, "Debit Card"),
        (0.95, "Swiggy", "Food", 2950.0, "UPI"),
    ]
    total_days = (end_date - start_date).days
    for frac, merchant, category, amount, mode in anomaly_specs:
        anom_date = start_date + timedelta(days=int(total_days * frac))
        rows.append(
            {
                "date": anom_date.isoformat(),
                "merchant": merchant,
                "category": category,
                "amount_inr": float(amount),
                "payment_mode": mode,
            }
        )

    df = pd.DataFrame(rows)
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date_dt", "merchant"], kind="mergesort").reset_index(drop=True)

    # Simulate realistic Indian student/young-professional bank balance:
    # Monthly allowance/stipend top-up calculated to keep month-to-month flow realistic.
    monthly_totals = df.groupby(df["date_dt"].dt.to_period("M"))["amount_inr"].sum()
    avg_monthly_spend = float(monthly_totals.mean()) if len(monthly_totals) > 0 else 25000.0
    monthly_allowance = round(avg_monthly_spend * 0.96, -2)  # Tight budget so overspending matters

    balance = monthly_allowance + 4000.0
    prev_period = None
    balances: list[float] = []
    for row in df.itertuples(index=False):
        period = row.date_dt.to_period("M")
        if prev_period is not None and period != prev_period:
            # Monthly allowance / pocket-money credit at start of new month
            balance = max(balance, 1200.0) + monthly_allowance
        prev_period = period
        balance = round(balance - float(row.amount_inr), 2)
        balances.append(balance)

    df["balance_after_txn"] = balances
    df = df.drop(columns=["date_dt"])

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def ensure_sample_data(output_path: str | Path = DEFAULT_DATA_PATH) -> Path:
    """Ensure the sample CSV exists on disk, generating it if missing."""
    out_path = Path(output_path)
    if not out_path.exists():
        generate_sample_data(out_path)
    return out_path


if __name__ == "__main__":
    generated = generate_sample_data()
    print(f"Generated {len(generated)} rows at {DEFAULT_DATA_PATH}")
