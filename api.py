"""FastAPI backend for FinGuard — ML analytics and grounded Gemini AI Coach."""

from __future__ import annotations

import importlib.util
import io
import os
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ai_coach import ask_ai_coach
from generate_data import DEFAULT_DATA_PATH, ensure_sample_data, generate_sample_data
from ml_engine import _prepare_df, detect_anomalies, get_spending_summary

REQUIRED_COLUMNS = {
    "date",
    "merchant",
    "category",
    "amount_inr",
    "payment_mode",
    "balance_after_txn",
}

app = FastAPI(
    title="FinGuard API",
    description="Backend API grounding Gemini 2.5 Flash in FinGuard's ML financial analytics.",
    version="1.0.0",
)

allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*").strip()
allowed_origins = (
    [origin.strip() for origin in allowed_origins_env.split(",") if origin.strip()]
    if allowed_origins_env != "*"
    else ["*"]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    gemini_configured: bool


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class CoachRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User budgeting or affordability question.")
    spending_summary: dict[str, Any] = Field(
        ..., description="JSON output produced by ml_engine.get_spending_summary."
    )
    chat_history: list[ChatMessage] = Field(default_factory=list)
    api_key: str | None = Field(
        default=None, description="Optional override for GEMINI_API_KEY."
    )


class CoachResponse(BaseModel):
    reply: str
    provider: str


class AnalyzeCSVRequest(BaseModel):
    csv_content: str = Field(..., min_length=1, description="Raw CSV string with required columns.")


class AnalysisResponse(BaseModel):
    transaction_count: int
    summary: dict[str, Any]
    anomalies: list[dict[str, Any]]
    charts: dict[str, list[dict[str, Any]]]


def _validate_and_analyze_df(raw_df: pd.DataFrame) -> AnalysisResponse:
    """Validate schema, run ML analytics, and build chart-ready payloads."""
    missing = REQUIRED_COLUMNS - set(raw_df.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"CSV is missing required column(s): {', '.join(sorted(missing))}",
        )

    cleaned = _prepare_df(raw_df)
    if cleaned.empty:
        raise HTTPException(
            status_code=400,
            detail="CSV contains no valid transaction rows after parsing.",
        )

    summary = get_spending_summary(cleaned)
    anomalies_df = detect_anomalies(cleaned)
    anomalies = (
        anomalies_df.to_dict(orient="records") if not anomalies_df.empty else []
    )

    cat_df = (
        cleaned.groupby("category", as_index=False)["amount_inr"]
        .sum()
        .sort_values("amount_inr", ascending=False)
    )
    category_breakdown = [
        {"category": str(row["category"]), "amount_inr": round(float(row["amount_inr"]), 2)}
        for _, row in cat_df.iterrows()
    ]

    daily_bal_df = (
        cleaned.assign(txn_date=cleaned["date"].dt.strftime("%Y-%m-%d"))
        .groupby("txn_date", as_index=False)
        .agg(balance_after_txn=("balance_after_txn", "last"))
        .sort_values("txn_date")
    )
    daily_balance = [
        {
            "date": str(row["txn_date"]),
            "balance_after_txn": round(float(row["balance_after_txn"]), 2),
        }
        for _, row in daily_bal_df.iterrows()
    ]

    return AnalysisResponse(
        transaction_count=int(len(cleaned)),
        summary=summary,
        anomalies=anomalies,
        charts={
            "category_breakdown": category_breakdown,
            "daily_balance": daily_balance,
        },
    )


def _parse_csv_text(csv_text: str) -> pd.DataFrame:
    """Parse raw CSV text into a DataFrame or raise HTTP 400."""
    if not csv_text or not csv_text.strip():
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty.")
    try:
        return pd.read_csv(io.StringIO(csv_text))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service health and whether a server-side Gemini API key is present."""
    return HealthResponse(
        status="ok",
        gemini_configured=bool(os.getenv("GEMINI_API_KEY", "").strip()),
    )


@app.get("/api/demo", response_model=AnalysisResponse)
def analyze_demo_data(
    refresh: bool = Query(
        default=False, description="Regenerate synthetic demo transactions before analyzing."
    ),
) -> AnalysisResponse:
    """Load (or regenerate) the demo Indian student dataset and return ML analytics."""
    if refresh:
        df = generate_sample_data(DEFAULT_DATA_PATH)
    else:
        path = ensure_sample_data(DEFAULT_DATA_PATH)
        df = pd.read_csv(path)
    return _validate_and_analyze_df(df)


@app.post("/api/analyze", response_model=AnalysisResponse)
def analyze_csv_json(payload: AnalyzeCSVRequest) -> AnalysisResponse:
    """Analyze CSV transactions submitted as raw text inside JSON."""
    raw_df = _parse_csv_text(payload.csv_content)
    return _validate_and_analyze_df(raw_df)


@app.post("/api/coach", response_model=CoachResponse)
def coach_endpoint(payload: CoachRequest) -> CoachResponse:
    """Answer user questions grounded strictly in Member 1's ML spending summary."""
    history = [{"role": m.role, "content": m.content} for m in payload.chat_history]
    result = ask_ai_coach(
        question=payload.question,
        spending_summary=payload.spending_summary,
        api_key=payload.api_key,
        chat_history=history,
    )
    return CoachResponse(reply=result["reply"], provider=result["provider"])


def _has_multipart_support() -> bool:
    """Check whether python-multipart is installed before registering UploadFile routes."""
    return (
        importlib.util.find_spec("python_multipart") is not None
        or importlib.util.find_spec("multipart") is not None
    )


if _has_multipart_support():

    @app.post("/api/analyze/upload", response_model=AnalysisResponse)
    async def analyze_csv_upload(file: UploadFile = File(...)) -> AnalysisResponse:
        """Analyze an uploaded multipart CSV transaction file."""
        raw_bytes = await file.read()
        try:
            csv_text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=400, detail="CSV file must be UTF-8 encoded."
            ) from exc
        raw_df = _parse_csv_text(csv_text)
        return _validate_and_analyze_df(raw_df)
