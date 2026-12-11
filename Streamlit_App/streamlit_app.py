"""PayNex_AI: Enterprise FinTech Streamlit Application."""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from Database.config import DB_NAME, MODELS_DIR
from Database.db import read_query, test_connection
from Machine_Learning.predict import (
    get_customer_list,
    predict_batch_dataframe,
    predict_single_invoice,
    save_single_prediction_to_mysql,
)

st.set_page_config(
    page_title="PayNex_AI | Cash Flow Intelligence",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Hide default Streamlit clutter */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}

    /* Sidebar polish */
    [data-testid="stSidebar"] {
        background-color: #0F172A;
        color: #F8FAFC;
    }
    [data-testid="stSidebar"] * {
        color: #E2E8F0;
    }
    [data-testid="stSidebar"] .stRadio label {
        padding: 0.45rem 0.6rem;
        border-radius: 8px;
        transition: background 0.2s ease;
    }
    [data-testid="stSidebar"] .stRadio label:hover {
        background-color: rgba(255, 255, 255, 0.08);
    }

    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #2563EB 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #CBD5E1;
        margin-top: 0.35rem;
    }

    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-card.amber { border-left-color: #D97706; }
    .kpi-card.red { border-left-color: #DC2626; }
    .kpi-card.green { border-left-color: #059669; }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
    }
    .kpi-delta {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.2rem;
    }

    /* Risk badges */
    .risk-badge {
        display: inline-block;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.9rem;
    }
    .risk-high { background: #FEE2E2; color: #B91C1C; border: 1px solid #FCA5A5; }
    .risk-medium { background: #FEF3C7; color: #B45309; border: 1px solid #FCD34D; }
    .risk-low { background: #D1FAE5; color: #047857; border: 1px solid #6EE7B7; }

    /* Sidebar status pill */
    .status-pill {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.4);
        color: #6EE7B7 !important;
        padding: 0.4rem 0.75rem;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        text-align: center;
    }
</style>
"""


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero-banner"><div class="hero-title">{title}</div>'
        f'<div class="hero-sub">{subtitle}</div></div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "", tone: str = "") -> None:
    cls = f"kpi-card {tone}".strip()
    st.markdown(
        f'<div class="{cls}"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-delta">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=16, t=44, b=16),
        font=dict(family="sans-serif", color="#1E293B", size=12),
        title_font=dict(size=15, color="#0F172A"),
        hovermode="x unified",
        xaxis=dict(showgrid=False, linecolor="#CBD5E1"),
        yaxis=dict(gridcolor="#E2E8F0", linecolor="#CBD5E1"),
    )
    return fig


@st.cache_data(ttl=120)
def load_overview_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    invoices = read_query(
        """
        SELECT i.invoice_id, i.customer_id, i.invoice_date, i.due_date, i.payment_date,
               i.invoice_amount, i.payment_terms, i.disputed, i.paperless_bill,
               i.status, i.delay_days, i.is_late, c.region
        FROM invoices i
        JOIN customers c ON i.customer_id = c.customer_id
        """
    )
    preds = read_query(
        """
        SELECT p.invoice_id, p.predicted_is_late, p.delay_probability,
               p.predicted_delay_days, p.risk_level, p.predicted_at
        FROM predictions p
        ORDER BY p.predicted_at DESC
        """
    )
    aging = read_query(
        """
        SELECT aging_bucket, COUNT(*) AS invoice_count, SUM(invoice_amount) AS total_amount
        FROM vw_invoice_aging
        GROUP BY aging_bucket
        """
    )
    return invoices, preds, aging


@st.cache_data(ttl=120)
def load_cashflow_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    history = read_query("SELECT cashflow_date, actual_inflow FROM vw_daily_cashflow")
    forecast = read_query(
        """
        SELECT forecast_date, predicted_inflow, lower_bound, upper_bound, model_version
        FROM cashflow_forecasts
        ORDER BY forecast_date ASC
        """
    )
    return history, forecast


def load_json_metrics(filename: str) -> dict:
    path = MODELS_DIR / filename
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def render_executive_overview() -> None:
    render_hero(
        "Executive Accounts Receivable Overview",
        "Real-time invoice portfolio health, payment delay trends, and ML risk segmentation",
    )

    invoices, preds, aging = load_overview_data()
    if invoices.empty:
        st.warning("No invoice records found in MySQL. Run `python -m src.ingest` first.")
        return

    invoices["invoice_date"] = pd.to_datetime(invoices["invoice_date"])
    total_billed = invoices["invoice_amount"].sum()
    paid_df = invoices[invoices["status"] == "Paid"]
    late_rate = (paid_df["is_late"].mean() * 100) if not paid_df.empty else 0.0
    avg_delay = paid_df.loc[paid_df["delay_days"] > 0, "delay_days"].mean()
    avg_delay = 0.0 if pd.isna(avg_delay) else avg_delay
    high_risk_cnt = int((preds["risk_level"] == "High").sum()) if not preds.empty else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Invoices", f"{len(invoices):,}", "Across 100 B2B customers")
    with c2:
        render_kpi_card("Total Billed Volume", f"${total_billed:,.2f}", "Settled & active receivables", "green")
    with c3:
        render_kpi_card("Late Payment Rate", f"{late_rate:.1f}%", f"Avg delay: {avg_delay:.1f} days", "amber")
    with c4:
        render_kpi_card("High-Risk Scored", f"{high_risk_cnt}", "Flagged in ML predictions", "red")

    st.write("")
    col_left, col_right = st.columns([3, 2])

    with col_left:
        with st.container(border=True):
            monthly = (
                invoices.assign(month=invoices["invoice_date"].dt.to_period("M").astype(str))
                .groupby("month", as_index=False)
                .agg(total_amount=("invoice_amount", "sum"), late_rate=("is_late", "mean"))
            )
            monthly["late_pct"] = (monthly["late_rate"] * 100).round(1)
            fig = px.bar(
                monthly,
                x="month",
                y="total_amount",
                color="late_pct",
                color_continuous_scale="RdYlGn_r",
                title="Monthly Invoice Volume ($) & Late Rate (%)",
                labels={"month": "Month", "total_amount": "Billed ($)", "late_pct": "Late %"},
            )
            st.plotly_chart(style_plotly(fig), use_container_width=True, config={"displayModeBar": False})

    with col_right:
        with st.container(border=True):
            if not preds.empty:
                risk_counts = preds["risk_level"].value_counts().reset_index()
                risk_counts.columns = ["risk_level", "count"]
                fig_pie = px.pie(
                    risk_counts,
                    names="risk_level",
                    values="count",
                    color="risk_level",
                    color_discrete_map={"High": "#DC2626", "Medium": "#D97706", "Low": "#059669"},
                    title="ML Risk Segmentation",
                    hole=0.55,
                )
                fig_pie.update_traces(textposition="inside", textinfo="percent+label")
                st.plotly_chart(style_plotly(fig_pie), use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("Run `python -m src.train_ml` to populate risk predictions.")

    if not aging.empty:
        with st.container(border=True):
            fig_age = px.bar(
                aging,
                x="aging_bucket",
                y="total_amount",
                text="invoice_count",
                color="aging_bucket",
                title="Receivables Aging Breakdown (`vw_invoice_aging`)",
                labels={"aging_bucket": "Aging Bucket", "total_amount": "Amount ($)"},
            )
            fig_age.update_traces(texttemplate="%{text} inv", textposition="outside")
            fig_age.update_layout(showlegend=False)
            st.plotly_chart(style_plotly(fig_age, height=320), use_container_width=True, config={"displayModeBar": False})


def render_single_predictor() -> None:
    render_hero(
        "Single Invoice Risk Predictor",
        "Score a new invoice in real time with customer MySQL history and SHAP explainability",
    )

    customers = get_customer_list()
    if customers.empty:
        st.warning("No customers found in MySQL.")
        return

    with st.container(border=True):
        with st.form("single_invoice_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                selected_cid = st.selectbox("Customer ID", customers["customer_id"].tolist())
                cust_row = customers.loc[customers["customer_id"] == selected_cid].iloc[0]
                invoice_id = st.text_input("New Invoice ID", value=f"INV-{date.today().strftime('%Y%m%d')}-01")
                invoice_amount = st.number_input("Invoice Amount ($)", min_value=1.0, value=120.0, step=10.0)

            with col2:
                inv_date = st.date_input("Invoice Date", value=date.today())
                due_date = st.date_input("Due Date", value=date.today() + timedelta(days=30))
                disputed = st.selectbox("Disputed?", ["No", "Yes"])

            with col3:
                paperless = st.selectbox("Billing Mode", ["Electronic", "Paper"])
                st.markdown("**Customer MySQL Profile**")
                st.caption(
                    f"Region: `{cust_row['region']}` | Credit Limit: `${float(cust_row['credit_limit']):,.0f}`\n\n"
                    f"Past Invoices: `{int(cust_row['total_invoices'])}` | "
                    f"Late Ratio: `{cust_row['late_payment_ratio']*100:.1f}%` | "
                    f"Avg Delay: `{cust_row['avg_delay_days']:.1f}d`"
                )

            submitted = st.form_submit_button("Predict Payment Risk", type="primary", use_container_width=True)

    if submitted:
        if due_date < inv_date:
            st.error("Due Date cannot be earlier than Invoice Date.")
            return

        past_cnt = int(cust_row["total_invoices"])
        past_avg_amt = float(cust_row["total_billed_amount"]) / max(1, past_cnt)

        result = predict_single_invoice(
            invoice_amount=invoice_amount,
            invoice_date=inv_date,
            due_date=due_date,
            disputed=disputed,
            paperless_bill=paperless,
            region=str(cust_row["region"]),
            credit_limit=float(cust_row["credit_limit"]),
            cust_past_invoice_count=past_cnt,
            cust_past_late_ratio=float(cust_row["late_payment_ratio"]),
            cust_past_avg_delay=float(cust_row["avg_delay_days"]),
            cust_past_avg_amount=past_avg_amt,
        )
        st.session_state["last_single_pred"] = {
            "invoice_id": invoice_id.strip(),
            "customer_id": selected_cid,
            "invoice_date": inv_date,
            "due_date": due_date,
            "invoice_amount": invoice_amount,
            "disputed": disputed,
            "paperless": paperless,
            "result": result,
        }

    if "last_single_pred" in st.session_state:
        saved = st.session_state["last_single_pred"]
        res = saved["result"]
        risk = res["risk_level"]
        tone = "red" if risk == "High" else ("amber" if risk == "Medium" else "green")
        badge_cls = f"risk-{risk.lower()}"

        st.markdown(
            f'<div style="margin: 0.75rem 0;">Risk Assessment: '
            f'<span class="risk-badge {badge_cls}">{risk} Risk</span></div>',
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Risk Level", risk, "Threshold-based bucket", tone)
        with m2:
            render_kpi_card("Delay Probability", f"{res['delay_probability']*100:.1f}%", "RandomForest confidence", tone)
        with m3:
            render_kpi_card("Predicted Delay", f"{res['predicted_delay_days']:.1f} days", "XGBRegressor estimate")
        with m4:
            render_kpi_card("Expected Payment", str(res["predicted_payment_date"]), "Due date + predicted delay")

        st.write("")
        with st.container(border=True):
            shap_df = res["shap_explanation"].sort_values("shap_impact")
            fig_shap = px.bar(
                shap_df,
                x="shap_impact",
                y="feature",
                orientation="h",
                color="shap_impact",
                color_continuous_scale="RdYlGn_r",
                title="SHAP Feature Drivers (+ increases delay risk, - reduces risk)",
            )
            st.plotly_chart(style_plotly(fig_shap, height=340), use_container_width=True, config={"displayModeBar": False})

        if st.button("Save Invoice & Prediction to MySQL", type="secondary"):
            if not saved["invoice_id"]:
                st.error("Please enter a valid Invoice ID.")
            else:
                save_single_prediction_to_mysql(
                    invoice_id=saved["invoice_id"],
                    customer_id=saved["customer_id"],
                    invoice_date=saved["invoice_date"],
                    due_date=saved["due_date"],
                    invoice_amount=saved["invoice_amount"],
                    disputed=saved["disputed"],
                    paperless_bill=saved["paperless"],
                    prediction=res,
                )
                st.cache_data.clear()
                st.success(f"Saved invoice '{saved['invoice_id']}' and its prediction to MySQL!")


def render_batch_prediction() -> None:
    render_hero(
        "Batch Invoice Risk Scoring",
        "Upload a CSV of pending invoices to score delay probability and export actionable reports",
    )

    sample_df = pd.DataFrame(
        {
            "invoice_id": ["BATCH-101", "BATCH-102"],
            "customer_id": ["0379-NEVHP", "8976-AMJEO"],
            "invoice_date": ["2026-12-01", "2026-12-05"],
            "due_date": ["2026-12-31", "2027-01-04"],
            "invoice_amount": [85.50, 240.00],
            "disputed": ["No", "Yes"],
            "paperless_bill": ["Electronic", "Paper"],
        }
    )

    with st.container(border=True):
        c_left, c_right = st.columns([2, 1])
        with c_left:
            uploaded = st.file_uploader("Upload Pending Invoices CSV", type=["csv"])
        with c_right:
            st.write("")
            st.write("")
            st.download_button(
                "Download Sample CSV Template",
                data=sample_df.to_csv(index=False).encode("utf-8"),
                file_name="paynex_batch_template.csv",
                mime="text/csv",
                use_container_width=True,
            )

    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            scored = predict_batch_dataframe(raw_df)
        except Exception as exc:
            st.error(f"Could not process CSV: {exc}")
            return

        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card("Invoices Scored", f"{len(scored):,}", "Successfully processed")
        with c2:
            render_kpi_card("High-Risk Invoices", f"{int((scored['risk_level'] == 'High').sum())}", "Immediate follow-up", "red")
        with c3:
            at_risk = scored.loc[scored["risk_level"] == "High", "invoice_amount"].sum()
            render_kpi_card("At-Risk Exposure", f"${at_risk:,.2f}", "High-risk invoice value", "amber")

        st.write("")
        with st.container(border=True):
            st.dataframe(scored, use_container_width=True)
            st.download_button(
                "Download Scored Predictions CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="paynex_batch_predictions.csv",
                mime="text/csv",
                type="primary",
            )


def render_cashflow_forecast() -> None:
    render_hero(
        "Cash Flow Intelligence (Deep Learning LSTM)",
        "30-day autoregressive cash inflow projection trained on historical MySQL settlements",
    )

    history, forecast = load_cashflow_data()
    dl_metrics = load_json_metrics("dl_metrics.json")

    if history.empty or forecast.empty:
        st.warning("Cash flow forecast not found. Run `python -m src.train_dl` first.")
        return

    history["cashflow_date"] = pd.to_datetime(history["cashflow_date"])
    forecast["forecast_date"] = pd.to_datetime(forecast["forecast_date"])

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Projected 30-Day Inflow", f"${forecast['predicted_inflow'].sum():,.2f}", "LSTM horizon total", "green")
    with c2:
        render_kpi_card("LSTM Test MAE", f"${dl_metrics.get('test_mae', 0):,.2f}/day", "Mean absolute daily error")
    with c3:
        render_kpi_card("LSTM Test RMSE", f"${dl_metrics.get('test_rmse', 0):,.2f}/day", f"Trained epochs: {dl_metrics.get('epochs_trained', '-')}")

    st.write("")
    with st.container(border=True):
        recent_hist = history.tail(90)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=recent_hist["cashflow_date"],
                y=recent_hist["actual_inflow"],
                mode="lines",
                name="Actual Inflow (Last 90 Days)",
                line=dict(color="#2563EB", width=2.2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=forecast["forecast_date"],
                y=forecast["predicted_inflow"],
                mode="lines+markers",
                name="LSTM Forecast (Next 30 Days)",
                line=dict(color="#D97706", width=2.5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=pd.concat([forecast["forecast_date"], forecast["forecast_date"][::-1]]),
                y=pd.concat([forecast["upper_bound"], forecast["lower_bound"][::-1]]),
                fill="toself",
                fillcolor="rgba(217, 119, 6, 0.14)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Confidence Band",
            )
        )
        fig.update_layout(
            title="Daily Cash Inflow: Historical vs 30-Day LSTM Forecast",
            xaxis_title="Date",
            yaxis_title="Cash Inflow ($)",
        )
        st.plotly_chart(style_plotly(fig, height=420), use_container_width=True, config={"displayModeBar": False})

    with st.container(border=True):
        st.subheader("30-Day Forecast Schedule")
        st.dataframe(forecast, use_container_width=True)


def render_model_insights() -> None:
    render_hero(
        "Model Insights & MySQL Explorer",
        "Benchmark metrics across ML/DL models, global SHAP drivers, and live database views",
    )

    ml_metrics = load_json_metrics("ml_metrics.json")
    if ml_metrics:
        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.subheader(f"Classification (Best: {ml_metrics.get('best_classifier')})")
                clf_df = pd.DataFrame(ml_metrics.get("classification_metrics", {})).T
                st.dataframe(clf_df, use_container_width=True)

        with col2:
            with st.container(border=True):
                st.subheader(f"Regression (Best: {ml_metrics.get('best_regressor')})")
                reg_df = pd.DataFrame(ml_metrics.get("regression_metrics", {})).T
                st.dataframe(reg_df, use_container_width=True)

        shap_global = pd.DataFrame(ml_metrics.get("top_shap_features", []))
        if not shap_global.empty:
            with st.container(border=True):
                fig = px.bar(
                    shap_global.sort_values("mean_abs_shap"),
                    x="mean_abs_shap",
                    y="feature",
                    orientation="h",
                    color="mean_abs_shap",
                    color_continuous_scale="Blues",
                    title="Global Top SHAP Risk Drivers",
                )
                st.plotly_chart(style_plotly(fig, height=340), use_container_width=True, config={"displayModeBar": False})

    with st.container(border=True):
        st.subheader("Live MySQL Customer Summary (`vw_customer_payment_summary`)")
        st.dataframe(get_customer_list().head(25), use_container_width=True)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## 💠 PayNex_AI")
        st.caption("Invoice Risk & Cash Flow Intelligence")
        st.divider()
        page = st.radio(
            "Navigation",
            [
                "📊 Executive Overview",
                "🎯 Single Invoice Predictor",
                "📂 Batch CSV Prediction",
                "📈 Cash Flow Forecast (LSTM)",
                "🧠 Model Insights & MySQL",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        db_ok = False
        try:
            db_ok = test_connection()
        except Exception:
            db_ok = False
        if db_ok:
            st.markdown(f'<div class="status-pill">● MySQL Connected: {DB_NAME}</div>', unsafe_allow_html=True)
        else:
            st.error("MySQL Disconnected")

    if page == "📊 Executive Overview":
        render_executive_overview()
    elif page == "🎯 Single Invoice Predictor":
        render_single_predictor()
    elif page == "📂 Batch CSV Prediction":
        render_batch_prediction()
    elif page == "📈 Cash Flow Forecast (LSTM)":
        render_cashflow_forecast()
    else:
        render_model_insights()


if __name__ == "__main__":
    main()
