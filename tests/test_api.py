"""Tests for FinGuard FastAPI endpoints and grounded AI coach."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from ai_coach import ask_ai_coach
from api import app
from backend_client import (
    analyze_csv_text,
    check_backend_health,
    fetch_demo_analysis,
    request_coach_reply,
)

client = TestClient(app)


class TestFinGuardAPI(unittest.TestCase):
    """Integration and grounding tests for FastAPI endpoints."""

    def test_health_endpoint(self) -> None:
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertIsInstance(body["gemini_configured"], bool)

    def test_demo_endpoint(self) -> None:
        resp = client.get("/api/demo")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertGreater(body["transaction_count"], 100)
        self.assertIn("forecast", body["summary"])
        self.assertIn("subscriptions", body["summary"])
        self.assertIn("category_breakdown", body["charts"])
        self.assertIn("daily_balance", body["charts"])
        self.assertIsInstance(body["anomalies"], list)

    def test_analyze_csv_valid(self) -> None:
        csv_text = (
            "date,merchant,category,amount_inr,payment_mode,balance_after_txn\n"
            "2026-05-01,Swiggy,Food,250,UPI,12000\n"
            "2026-05-02,Uber,Travel,180,UPI,11820\n"
            "2026-05-03,Netflix,Subscriptions,649,Auto-Pay,11171\n"
            "2026-05-04,Zomato,Food,320,UPI,10851\n"
        )
        resp = client.post("/api/analyze", json={"csv_content": csv_text})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["transaction_count"], 4)
        self.assertEqual(body["summary"]["forecast"]["current_balance"], 10851.0)

    def test_analyze_csv_missing_column(self) -> None:
        bad_csv = "date,merchant,amount_inr\n2026-05-01,Swiggy,250\n"
        resp = client.post("/api/analyze", json={"csv_content": bad_csv})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("missing required column", resp.json()["detail"].lower())

    def test_coach_endpoint_grounded_fallback(self) -> None:
        demo_resp = client.get("/api/demo")
        self.assertEqual(demo_resp.status_code, 200)
        summary = demo_resp.json()["summary"]

        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            resp = client.post(
                "/api/coach",
                json={
                    "question": "Can I buy ₹3,500 sneakers this week?",
                    "spending_summary": summary,
                    "chat_history": [
                        {"role": "user", "content": "How is my balance looking?"},
                        {"role": "assistant", "content": "Checking your forecast now."},
                    ],
                },
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("₹", body["reply"])
        self.assertIn("Verdict:", body["reply"])
        self.assertIn("Fallback", body["provider"])

    def test_ask_ai_coach_direct_with_history(self) -> None:
        summary = {
            "forecast": {
                "current_balance": 6000.0,
                "projected_eom_balance": 4200.0,
                "risk_status": "Caution",
                "days_in_month": 30,
                "days_elapsed": 20,
            },
            "subscription_burn": 649.0,
            "subscriptions": [
                {
                    "merchant": "Netflix",
                    "category": "Subscriptions",
                    "amount_inr": 649.0,
                    "payment_mode": "Auto-Pay",
                }
            ],
            "top_3_categories": [
                {"category": "Food", "amount_inr": 4500.0, "share_pct": 55.0}
            ],
            "recent_anomalies": [],
        }
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            res = ask_ai_coach(
                "Can I afford ₹3,500 sneakers?",
                summary,
                chat_history=[{"role": "user", "content": "Hi"}],
            )
        self.assertIn("Cash-Crunch Risk", res["reply"])
        self.assertIn("Actionable trade-off", res["reply"])

    def test_rule_based_coach_distinct_intents(self) -> None:
        summary = {
            "forecast": {
                "current_balance": 12000.0,
                "projected_eom_balance": 4500.0,
                "risk_status": "Caution",
                "days_in_month": 30,
                "days_elapsed": 20,
                "daily_burn_rate": 750.0,
                "month_spend_so_far": 15000.0,
            },
            "total_monthly_spend": 15000.0,
            "average_monthly_spend": 14000.0,
            "subscription_burn": 649.0,
            "subscription_count": 1,
            "subscriptions": [
                {
                    "merchant": "Netflix",
                    "category": "Subscriptions",
                    "amount_inr": 649.0,
                    "payment_mode": "Auto-Pay",
                }
            ],
            "top_3_categories": [
                {"category": "Food", "amount_inr": 6000.0, "share_pct": 40.0},
                {"category": "Shopping", "amount_inr": 4000.0, "share_pct": 26.7},
            ],
            "anomaly_count": 1,
            "recent_anomalies": [
                {
                    "date": "2026-05-18",
                    "merchant": "Amazon",
                    "category": "Shopping",
                    "amount_inr": 6890.0,
                    "reason": "6.0x above Shopping median (₹1,148)",
                }
            ],
        }
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            k_res = ask_ai_coach("Can I buy 2.5k headphones?", summary)
            self.assertIn("₹2,500", k_res["reply"])
            self.assertIn("Verdict:", k_res["reply"])

            sub_res = ask_ai_coach("Should I cancel Netflix?", summary)
            self.assertIn("Subscription Check — Netflix", sub_res["reply"])
            self.assertIn("₹5,149", sub_res["reply"])

            bal_res = ask_ai_coach("What is my safe daily budget for the next 10 days?", summary)
            self.assertIn("Balance & Cashflow Forecast", bal_res["reply"])
            self.assertIn("Safe Daily Budget", bal_res["reply"])

            cat_res = ask_ai_coach("How much did I spend on Swiggy?", summary)
            self.assertIn("Food Spending Snapshot", cat_res["reply"])

            anom_res = ask_ai_coach("Any unusual spikes?", summary)
            self.assertIn("anomalous high-spend spike", anom_res["reply"])

            save_res = ask_ai_coach("How can I save money?", summary)
            self.assertIn("Top Actionable Ways", save_res["reply"])

            misc_res = ask_ai_coach("Hello there!", summary)
            self.assertIn("Offline Rule-Based Mode", misc_res["reply"])


class TestBackendClient(unittest.TestCase):
    """Tests for backend_client FastAPI calls and local fallback resilience."""

    def test_fallback_when_backend_unreachable(self) -> None:
        unreachable = "http://127.0.0.1:59999"
        health = check_backend_health(api_url=unreachable)
        self.assertFalse(health["reachable"])
        self.assertEqual(health["mode"], "Local In-Process Fallback")

        demo_data, transport = fetch_demo_analysis(api_url=unreachable, refresh=False)
        self.assertEqual(transport, "Local Fallback")
        self.assertGreater(demo_data["transaction_count"], 100)

        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            reply, coach_transport = request_coach_reply(
                question="Can I buy ₹3,500 sneakers this week?",
                spending_summary=demo_data["summary"],
                chat_history=[{"role": "user", "content": "Check my balance"}],
                api_url=unreachable,
            )
        self.assertEqual(coach_transport, "Local Fallback")
        self.assertIn("₹", reply["reply"])

    def test_analyze_csv_fallback_validation_error(self) -> None:
        unreachable = "http://127.0.0.1:59999"
        with self.assertRaises(ValueError):
            analyze_csv_text("date,merchant\n2026-05-01,Swiggy\n", api_url=unreachable)

    def test_fastapi_client_via_mock_http(self) -> None:
        class _DummyResp:
            def __init__(self, status_code: int, data: dict) -> None:
                self.status_code = status_code
                self._data = data

            def raise_for_status(self) -> None:
                if self.status_code >= 400:
                    raise RuntimeError(f"HTTP {self.status_code}")

            def json(self) -> dict:
                return self._data

        class _DummyClient:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args) -> None:
                return None

            def get(self, url: str, params=None):
                if url.endswith("/health"):
                    return _DummyResp(200, {"status": "ok", "gemini_configured": True})
                return _DummyResp(
                    200,
                    {
                        "transaction_count": 10,
                        "summary": {"forecast": {}, "subscriptions": []},
                        "anomalies": [],
                        "charts": {"category_breakdown": [], "daily_balance": []},
                    },
                )

            def post(self, url: str, json=None):
                if url.endswith("/api/coach"):
                    return _DummyResp(200, {"reply": "Verdict: Yes", "provider": "Gemini 2.5 Flash"})
                return _DummyResp(400, {"detail": "CSV is missing required column(s): category"})

        with patch("backend_client.httpx.Client", _DummyClient):
            health = check_backend_health("http://mockserver")
            self.assertTrue(health["reachable"])
            self.assertTrue(health["gemini_configured"])

            demo_data, transport = fetch_demo_analysis("http://mockserver")
            self.assertEqual(transport, "FastAPI")
            self.assertEqual(demo_data["transaction_count"], 10)

            coach_res, coach_transport = request_coach_reply(
                "Can I afford ₹1,000?", {"forecast": {}}, api_url="http://mockserver"
            )
            self.assertEqual(coach_transport, "FastAPI")
            self.assertEqual(coach_res["provider"], "Gemini 2.5 Flash")

            with self.assertRaises(ValueError):
                analyze_csv_text("bad,csv\n1,2\n", api_url="http://mockserver")


if __name__ == "__main__":
    unittest.main()
