# 🛡️ FinGuard — AI Subscription & Overspending Coach

**FinGuard** is a lightweight, modular MVP web application tailored for Indian UPI & card users (INR / ₹). It detects hidden recurring subscriptions, flags sudden overspending anomalies, forecasts end-of-month bank balances using machine learning, and powers a grounded **"Can I Afford This?"** AI financial coach.

---

## Project Overview

Young professionals and students in India make dozens of small daily UPI payments across Swiggy, Zomato, Blinkit, Uber, and local Kirana stores while silent Auto-Pay subscriptions quietly drain monthly budgets. FinGuard solves this by:

- **Forecasting Month-End Cashflow:** Uses Scikit-Learn `LinearRegression` on daily cumulative spend to project End-of-Month balance and assign a clear risk badge (**Safe**, **Caution**, or **Cash-Crunch Risk**).
- **Catching Hidden Subscriptions:** Automatically discovers recurring monthly charges (e.g., Netflix ₹649, Spotify ₹119, Cult.fit Gym ₹1,500) and computes total monthly subscription burn.
- **Flagging Overspending Spikes:** Runs Scikit-Learn `IsolationForest` to highlight unusual one-off high-spend anomalies compared to category medians.
- **Grounded AI Coaching:** Integrates **Gemini 2.5 Flash** (`google-genai`) strictly grounded in ML output—with an automatic rule-based fallback so demos never crash without an API key.

---

## Tech Stack

- **Frontend / UI:** Streamlit, Plotly
- **Data & ML:** Pandas, NumPy, Scikit-Learn (`LinearRegression`, `IsolationForest`)
- **AI Coach:** Google GenAI SDK (`google-genai`, `gemini-2.5-flash`) + Rule-Based Fallback
- **Testing & CI:** Pytest, GitHub Actions

---

## Architecture

```text
finguard/
├── app.py                     # Streamlit dashboard, KPI cards, Plotly charts & AI Coach chat UI
├── generate_data.py           # Synthetic 6-month Indian UPI/card transaction generator
├── ml_engine.py               # Forecasting, IsolationForest anomaly detection & subscription finder
├── ai_coach.py                # Gemini 2.5 Flash integration + deterministic fallback coach
├── data/
│   └── sample_upi_transactions.csv  # Auto-generated demo dataset (~600 rows)
├── tests/
│   └── test_ml.py             # Unit tests for forecasting & subscription detection
├── .github/workflows/
│   └── ci.yml                 # Automated pytest CI on push to main
├── requirements.txt
└── README.md
```

---

## Team Roles (Placeholder)

| Role | Responsibility | Owner |
| :--- | :--- | :--- |
| **ML & Data Lead** | Synthetic UPI data generation, forecasting & anomaly models | *TBD* |
| **AI & Prompt Engineer** | Gemini 2.5 Flash integration, grounding & fallback logic | *TBD* |
| **Frontend / UI Lead** | Streamlit dashboard, Plotly visuals & user experience | *TBD* |
| **QA & DevOps** | Pytest suite, CSV validation & GitHub Actions CI | *TBD* |

---

## Setup Instructions

1. **Clone & enter the project directory:**
   ```bash
   cd finguard
   ```

2. **Create a virtual environment & install dependencies:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **(Optional) Configure Gemini API Key:**
   ```bash
   # Windows PowerShell:
   $env:GEMINI_API_KEY="your_api_key_here"
   # macOS / Linux:
   # export GEMINI_API_KEY="your_api_key_here"
   ```
   *(You can also paste the key directly in the Streamlit sidebar, or leave it blank to use the smart rule-based fallback.)*

4. **Run the application:**
   ```bash
   streamlit run app.py
   ```
   *Note: If `data/sample_upi_transactions.csv` does not exist, `app.py` automatically runs `generate_data.py` on startup.*

5. **Run unit tests:**
   ```bash
   python -m pytest -v
   ```
