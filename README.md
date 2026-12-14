# PayNex_AI: AI-Powered Invoice Payment Prediction & Cash Flow Intelligence System

An end-to-end intermediate-level FinTech Data Science & Business Intelligence system that predicts B2B invoice payment delays, estimates delay duration, forecasts 30-day cash inflows using Deep Learning, and surfaces actionable insights via **Streamlit** and **Power BI** backed by **MySQL**.

## Tech Stack
- **Database:** MySQL with normalized schema & analytical views
- **Language:** Python 3.13
- **Machine Learning:** Scikit-Learn, XGBoost, SHAP (Explainable AI)
- **Deep Learning:** TensorFlow / Keras (2-layer LSTM Cash Flow Forecasting)
- **Interactive App:** Streamlit + Plotly (5-page FinTech UI)
- **Business Intelligence:** Power BI Desktop (`PowerBI/PayNex_AI_Dashboard.pbix`)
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
├── PowerBI/            # Power BI (.pbix) 3-page Executive Dashboard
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

## Step-by-Step Guide to Run on Any Laptop (From GitHub)

### Prerequisites
- **Python 3.10+** (Tested on Python 3.13)
- **MySQL Server 8.0+** (Running locally)
- **Git**
- **Power BI Desktop** *(Optional, to view the `.pbix` dashboard)*

### 1. Clone the Repository
```powershell
git clone https://github.com/niranjananandan/PayNex_AI.git
cd PayNex_AI
```

### 2. Create Virtual Environment & Install Packages
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(On macOS/Linux, activate with `source .venv/bin/activate`.)*

### 3. Add the Dataset
- Download **IBM Late Payment Histories** (`WA_Fn-UseC_-Accounts-Receivable.csv`) from Kaggle.
- Place the CSV file inside:
  ```text
  Data/raw/WA_Fn-UseC_-Accounts-Receivable.csv
  ```

### 4. Configure MySQL Credentials (`.env`)
```powershell
Copy-Item .env.example .env
```
Open `.env` and set your local MySQL password:
```env
DB_HOST=localhost
DB_PORT=3306
DB_USER=root
DB_PASSWORD=your_mysql_password_here
DB_NAME=paynex_ai
```

### 5. Initialize MySQL Database & Load Data
```powershell
python -m Database.db
python -m Database.ingest
```

### 6. Run Feature Engineering, ML & Deep Learning Training
```powershell
python -m Machine_Learning.features
python -m Machine_Learning.train_ml
python -m Deep_Learning.train_dl
```

### 7. Launch the Streamlit Application
```powershell
streamlit run Streamlit_App/streamlit_app.py
```
Open **`http://localhost:8501`** in your browser.

### 8. Open the Power BI Dashboard
- Open `PowerBI/PayNex_AI_Dashboard.pbix` in **Power BI Desktop** and click **Home → Refresh** to sync with your local MySQL database.
