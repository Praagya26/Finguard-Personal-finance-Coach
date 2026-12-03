"""Unit tests for FinGuard ML engine."""

from __future__ import annotations

import pandas as pd

from generate_data import DEFAULT_DATA_PATH, ensure_sample_data
from ml_engine import detect_subscriptions, predict_month_end_balance


def _load_sample_df() -> pd.DataFrame:
    """Ensure sample dataset exists and load it into a DataFrame."""
    path = ensure_sample_data(DEFAULT_DATA_PATH)
    return pd.read_csv(path)


def test_predict_month_end_balance() -> None:
    """Verify month-end balance forecast runs and returns valid structure and risk status."""
    df = _load_sample_df()
    result = predict_month_end_balance(df)

    assert isinstance(result, dict)
    assert "current_balance" in result
    assert "projected_eom_balance" in result
    assert result["risk_status"] in {"Safe", "Caution", "Cash-Crunch Risk"}
    assert isinstance(result["projected_eom_balance"], float)


def test_detect_subscriptions() -> None:
    """Verify recurring subscription detection runs and catches injected monthly bills."""
    df = _load_sample_df()
    result = detect_subscriptions(df)

    assert isinstance(result, dict)
    assert result["subscription_count"] >= 3
    assert result["total_monthly_burn"] > 0

    detected_merchants = {sub["merchant"] for sub in result["subscriptions"]}
    assert "Netflix" in detected_merchants
    assert "Spotify" in detected_merchants
    assert "Cult.fit Gym" in detected_merchants
