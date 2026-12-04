"""HTTP client for FinGuard FastAPI backend with graceful local fallback."""

from __future__ import annotations

import os
from typing import Any

import httpx
from fastapi import HTTPException

from ai_coach import ask_ai_coach
from api import _parse_csv_text, _validate_and_analyze_df, analyze_demo_data

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def _extract_error_detail(response: httpx.Response) -> str:
    """Extract a readable error message from a FastAPI error response."""
    try:
        payload = response.json()
        if isinstance(payload, dict) and "detail" in payload:
            return str(payload["detail"])
    except Exception:
        pass
    return f"Backend returned HTTP {response.status_code}."


def check_backend_health(api_url: str = DEFAULT_API_URL) -> dict[str, Any]:
    """Check whether the FastAPI service is reachable and configured."""
    base = api_url.rstrip("/")
    try:
        with httpx.Client(timeout=2.5) as client:
            resp = client.get(f"{base}/health")
            resp.raise_for_status()
            data = resp.json()
            return {
                "reachable": True,
                "gemini_configured": bool(data.get("gemini_configured", False)),
                "mode": "FastAPI Backend",
            }
    except httpx.HTTPError:
        return {
            "reachable": False,
            "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "mode": "Local In-Process Fallback",
        }


def fetch_demo_analysis(
    api_url: str = DEFAULT_API_URL, refresh: bool = False
) -> tuple[dict[str, Any], str]:
    """Fetch demo persona analytics from FastAPI, or fall back locally if unreachable."""
    base = api_url.rstrip("/")
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{base}/api/demo", params={"refresh": refresh})
            resp.raise_for_status()
            return resp.json(), "FastAPI"
    except httpx.HTTPError:
        result = analyze_demo_data(refresh=refresh)
        return result.model_dump(), "Local Fallback"


def analyze_csv_text(
    csv_content: str, api_url: str = DEFAULT_API_URL
) -> tuple[dict[str, Any], str]:
    """Send CSV content to FastAPI for ML analysis, raising ValueError on bad CSV."""
    base = api_url.rstrip("/")
    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(f"{base}/api/analyze", json={"csv_content": csv_content})
            if 400 <= resp.status_code < 500:
                raise ValueError(_extract_error_detail(resp))
            resp.raise_for_status()
            return resp.json(), "FastAPI"
    except ValueError:
        raise
    except httpx.HTTPError:
        try:
            raw_df = _parse_csv_text(csv_content)
            result = _validate_and_analyze_df(raw_df)
            return result.model_dump(), "Local Fallback"
        except HTTPException as exc:
            raise ValueError(str(exc.detail)) from exc


def request_coach_reply(
    question: str,
    spending_summary: dict[str, Any],
    chat_history: list[dict[str, str]] | None = None,
    api_key: str | None = None,
    api_url: str = DEFAULT_API_URL,
) -> tuple[dict[str, str], str]:
    """Request grounded AI coach advice from FastAPI, with local fallback."""
    base = api_url.rstrip("/")
    sanitized_history = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
        for m in (chat_history or [])
        if m.get("role") in {"user", "assistant"} and str(m.get("content", "")).strip()
    ]
    payload = {
        "question": question,
        "spending_summary": spending_summary,
        "chat_history": sanitized_history,
        "api_key": api_key or None,
    }
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(f"{base}/api/coach", json=payload)
            resp.raise_for_status()
            return resp.json(), "FastAPI"
    except httpx.HTTPError:
        result = ask_ai_coach(
            question=question,
            spending_summary=spending_summary,
            api_key=api_key,
            chat_history=sanitized_history,
        )
        return result, "Local Fallback"
