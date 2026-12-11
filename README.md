# PayNex_AI: AI-Powered Invoice Payment Prediction & Cash Flow Intelligence System

An end-to-end intermediate-level FinTech Data Science & Business Intelligence system that predicts B2B invoice payment delays, estimates delay duration, forecasts 30-day cash inflows using Deep Learning, and surfaces actionable insights via **Streamlit** and **Power BI** backed by **MySQL**.

## Tech Stack
- **Database:** MySQL with normalized schema & analytical views
- **Language:** Python 3.13
- **Machine Learning:** Scikit-Learn, XGBoost, SHAP (Explainable AI)
- **Deep Learning:** TensorFlow / Keras (2-layer LSTM Cash Flow Forecasting)
- **Interactive App:** Streamlit + Plotly (5-page FinTech UI)
- **Business Intelligence:** Power BI Desktop (`powerbi/PayNex_AI_Dashboard.pbix`)
- **Version Control:** Git & GitHub

## Key Results (Observed on Test Set)
- **Dataset:** 2,466 B2B invoices across 100 customers (`2012-01-03` to `2013-12-02`, 35.56% late rate)
- **Late Payment Classification (`is_late`):** Best Model **RandomForest** — ROC-AUC: **0.8968**, F1: **0.7031**, Accuracy: **82.39%**
- **Delay Duration Regression (`delay_days`):** Best Model **XGBRegressor** — MAE: **1.9355 days**, RMSE: **3.4590 days**
- **Top SHAP Drivers:** `cust_past_avg_delay`, `cust_past_late_ratio`, `disputed_flag`, `paperless_flag`
- **30-Day Cash Flow Forecast (LSTM):** Test MAE: **$96.73/day**, Projected 30-Day Inflow: **$5,437.37**

## Project Structure
```text
PayNex_AI/
├── Database/           # MySQL schema, views, config, DB connector & data ingestion
├── Machine_Learning/   # Feature engineering, RF/XGBoost training, SHAP & inference
├── Deep_Learning/      # 2-layer LSTM cash flow forecasting
├── Streamlit_App/      # Multi-page interactive FinTech UI
├── powerbi/            # Power BI (.pbix) 3-page Executive Dashboard
├── Data/
│   ├── raw/            # Raw Kaggle CSV (ignored in Git)
│   └── processed/      # Cleaned CSV exports
├── Models/             # Saved ML (.joblib), DL (.keras), and metrics JSON
├── Explain_PDF/        # Phase-by-phase study & viva PDFs (Phase 0 - Phase 7)
├── .streamlit/         # Streamlit FinTech theme config
├── .env.example        # Environment variable template
├── requirements.txt    # Python dependencies
└── README.md
```

## Setup & Run Instructions
1. **Create Virtual Environment & Install Dependencies**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Configure MySQL Credentials**
   - Copy `.env.example` to `.env` and set your MySQL `DB_PASSWORD`.
3. **Initialize MySQL, Ingest Data & Train Models**
   ```powershell
   python -m Database.db
   python -m Database.ingest
   python -m Machine_Learning.features
   python -m Machine_Learning.train_ml
   python -m Deep_Learning.train_dl
   ```
4. **Launch Streamlit App**
   ```powershell
   streamlit run Streamlit_App/streamlit_app.py
   ```
5. **Open Power BI Dashboard**
   - Open `powerbi/PayNex_AI_Dashboard.pbix` in Power BI Desktop.
