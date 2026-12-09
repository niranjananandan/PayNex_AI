# PayNex_AI: AI-Powered Invoice Payment Prediction & Cash Flow Intelligence System

An end-to-end intermediate-level Data Science & Business Intelligence system that predicts B2B invoice payment delays, estimates delay duration, forecasts future cash inflows using Deep Learning, and surfaces actionable insights via **Streamlit** and **Power BI** backed by **MySQL**.

## Tech Stack
- **Database:** MySQL (`SQLAlchemy` + `PyMySQL`)
- **Language:** Python
- **Machine Learning:** Scikit-Learn, XGBoost, SHAP (Explainability)
- **Deep Learning:** TensorFlow / Keras (LSTM Cash Flow Forecasting)
- **Interactive App:** Streamlit + Plotly
- **Business Intelligence:** Power BI Desktop
- **Version Control:** Git & GitHub

## Project Structure
```text
PayNex_AI/
├── app/                # Multi-page Streamlit application
├── data/
│   ├── raw/            # Raw downloaded dataset (ignored in Git)
│   └── processed/      # Processed datasets & exports
├── models/             # Saved ML (.joblib) and DL (.keras) models
├── notebooks/          # EDA and experimentation notebooks
├── powerbi/            # Power BI (.pbix) dashboard
├── sql/                # MySQL schema and analytical views
├── src/                # Modular Python source code
├── .env.example        # Environment variable template
├── requirements.txt    # Python dependencies
└── README.md
```

## Setup Instructions
1. **Clone & Create Virtual Environment**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Configure MySQL Credentials**
   - Copy `.env.example` to `.env` and set your MySQL `DB_PASSWORD`.
3. **Initialize MySQL Database**
   ```bash
   python -m src.db
   ```
4. **Run Streamlit App**
   ```bash
   streamlit run app/streamlit_app.py
   ```
