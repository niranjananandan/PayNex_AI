"""Inference, SHAP explanation, and MySQL logging helpers for PayNex_AI."""

from datetime import date, timedelta
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline
from sqlalchemy import text

from Database.config import MODELS_DIR
from Database.db import get_engine, read_query


@lru_cache(maxsize=1)
def load_ml_artifacts() -> tuple[Any, Any, list[str]]:
    """Load trained classifier, regressor, and ordered feature column list."""
    clf = joblib.load(MODELS_DIR / "clf_model.joblib")
    reg = joblib.load(MODELS_DIR / "reg_model.joblib")
    feature_cols = joblib.load(MODELS_DIR / "feature_columns.joblib")
    return clf, reg, feature_cols


def assign_risk_level(prob: float) -> str:
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


def get_customer_list() -> pd.DataFrame:
    """Fetch customer summary from MySQL view for dropdowns and history lookup."""
    query = """
    SELECT
        customer_id,
        customer_name,
        region,
        credit_limit,
        total_invoices,
        total_billed_amount,
        avg_delay_days,
        late_payment_ratio
    FROM vw_customer_payment_summary
    ORDER BY customer_id ASC
    """
    return read_query(query)


def build_single_feature_row(
    invoice_amount: float,
    invoice_date: date,
    due_date: date,
    disputed: str,
    paperless_bill: str,
    region: str,
    credit_limit: float,
    cust_past_invoice_count: int,
    cust_past_late_ratio: float,
    cust_past_avg_delay: float,
    cust_past_avg_amount: float,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Assemble a single-row DataFrame matching the trained model's feature columns."""
    inv_ts = pd.Timestamp(invoice_date)
    due_ts = pd.Timestamp(due_date)
    payment_terms = max(1, (due_ts - inv_ts).days)
    avg_amt = max(1.0, float(cust_past_avg_amount))
    cred_lim = max(1.0, float(credit_limit))

    row = {col: 0.0 for col in feature_cols}
    row.update(
        {
            "invoice_amount": float(invoice_amount),
            "payment_terms": float(payment_terms),
            "credit_limit": float(credit_limit),
            "invoice_month": float(inv_ts.month),
            "invoice_dayofweek": float(inv_ts.day_of_week),
            "is_quarter_end": float(int(inv_ts.is_quarter_end)),
            "cust_past_invoice_count": float(cust_past_invoice_count),
            "cust_past_late_ratio": float(cust_past_late_ratio),
            "cust_past_avg_delay": float(cust_past_avg_delay),
            "cust_past_avg_amount": float(cust_past_avg_amount),
            "amount_to_cust_avg_ratio": float(invoice_amount) / avg_amt,
            "credit_utilization": float(invoice_amount) / cred_lim,
            "disputed_flag": 1.0 if disputed == "Yes" else 0.0,
            "paperless_flag": 1.0 if paperless_bill == "Electronic" else 0.0,
        }
    )

    region_col = f"region_{region}"
    if region_col in row:
        row[region_col] = 1.0

    return pd.DataFrame([row], columns=feature_cols)


def explain_single_prediction(clf_model: Any, X_row: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Return top contributing features for a single prediction using SHAP."""
    if isinstance(clf_model, Pipeline):
        X_scaled = clf_model.named_steps["scaler"].transform(X_row)
        explainer = shap.LinearExplainer(clf_model.named_steps["model"], X_scaled)
        vals = explainer.shap_values(X_scaled)[0]
    else:
        explainer = shap.TreeExplainer(clf_model)
        vals = explainer.shap_values(X_row)
        if isinstance(vals, list):
            vals = vals[1][0]
        elif isinstance(vals, np.ndarray) and vals.ndim == 3:
            vals = vals[0, :, 1]
        else:
            vals = vals[0]

    contrib = pd.DataFrame(
        {
            "feature": X_row.columns,
            "feature_value": X_row.iloc[0].values,
            "shap_impact": vals,
        }
    )
    contrib["abs_impact"] = contrib["shap_impact"].abs()
    return contrib.sort_values("abs_impact", ascending=False).head(top_n).drop(columns=["abs_impact"])


def predict_single_invoice(
    invoice_amount: float,
    invoice_date: date,
    due_date: date,
    disputed: str,
    paperless_bill: str,
    region: str,
    credit_limit: float,
    cust_past_invoice_count: int = 0,
    cust_past_late_ratio: float = 0.0,
    cust_past_avg_delay: float = 0.0,
    cust_past_avg_amount: float | None = None,
) -> dict[str, Any]:
    """Run risk classification, delay regression, and SHAP explanation for one invoice."""
    clf, reg, feature_cols = load_ml_artifacts()
    if cust_past_avg_amount is None or cust_past_avg_amount <= 0:
        cust_past_avg_amount = invoice_amount

    X_row = build_single_feature_row(
        invoice_amount=invoice_amount,
        invoice_date=invoice_date,
        due_date=due_date,
        disputed=disputed,
        paperless_bill=paperless_bill,
        region=region,
        credit_limit=credit_limit,
        cust_past_invoice_count=cust_past_invoice_count,
        cust_past_late_ratio=cust_past_late_ratio,
        cust_past_avg_delay=cust_past_avg_delay,
        cust_past_avg_amount=cust_past_avg_amount,
        feature_cols=feature_cols,
    )

    prob = float(clf.predict_proba(X_row)[0, 1])
    pred_late = int(prob >= 0.50)
    pred_delay = max(0.0, float(reg.predict(X_row)[0]))
    pred_pay_date = due_date + timedelta(days=int(round(pred_delay)))
    shap_df = explain_single_prediction(clf, X_row, top_n=6)

    return {
        "delay_probability": round(prob, 4),
        "predicted_is_late": pred_late,
        "predicted_delay_days": round(pred_delay, 2),
        "predicted_payment_date": pred_pay_date,
        "risk_level": assign_risk_level(prob),
        "shap_explanation": shap_df,
    }


def predict_batch_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Validate and score a batch DataFrame of invoices using customer history from MySQL."""
    required = {"invoice_amount", "invoice_date", "due_date"}
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(f"Uploaded CSV is missing required columns: {sorted(missing)}")

    df = raw_df.copy()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    df["due_date"] = pd.to_datetime(df["due_date"], errors="coerce")
    df["invoice_amount"] = pd.to_numeric(df["invoice_amount"], errors="coerce")

    if df[["invoice_date", "due_date", "invoice_amount"]].isnull().any().any():
        raise ValueError("CSV contains invalid dates or non-numeric invoice_amount values.")

    cust_df = get_customer_list().set_index("customer_id")
    clf, reg, feature_cols = load_ml_artifacts()

    feature_rows = []
    for _, r in df.iterrows():
        cid = str(r.get("customer_id", "")).strip()
        if cid and cid in cust_df.index:
            c = cust_df.loc[cid]
            past_cnt = int(c["total_invoices"])
            past_late = float(c["late_payment_ratio"])
            past_delay = float(c["avg_delay_days"])
            past_amt = float(c["total_billed_amount"]) / max(1, past_cnt)
            region = str(r.get("region", c["region"]))
            credit_lim = float(r.get("credit_limit", c["credit_limit"]))
        else:
            past_cnt = 0
            past_late = 0.0
            past_delay = 0.0
            past_amt = float(r["invoice_amount"])
            region = str(r.get("region", "Region-391"))
            credit_lim = float(r.get("credit_limit", max(1000.0, float(r["invoice_amount"]) * 3)))

        feat = build_single_feature_row(
            invoice_amount=float(r["invoice_amount"]),
            invoice_date=r["invoice_date"].date(),
            due_date=r["due_date"].date(),
            disputed=str(r.get("disputed", "No")).strip(),
            paperless_bill=str(r.get("paperless_bill", "Electronic")).strip(),
            region=region,
            credit_limit=credit_lim,
            cust_past_invoice_count=past_cnt,
            cust_past_late_ratio=past_late,
            cust_past_avg_delay=past_delay,
            cust_past_avg_amount=past_amt,
            feature_cols=feature_cols,
        )
        feature_rows.append(feat)

    X_batch = pd.concat(feature_rows, ignore_index=True)
    probs = clf.predict_proba(X_batch)[:, 1]
    delays = np.clip(reg.predict(X_batch), 0, None).round(2)

    out = df.copy()
    out["delay_probability"] = np.round(probs, 4)
    out["predicted_is_late"] = (probs >= 0.50).astype(int)
    out["predicted_delay_days"] = delays
    out["risk_level"] = [assign_risk_level(p) for p in probs]
    out["predicted_payment_date"] = (
        out["due_date"] + pd.to_timedelta(np.round(delays).astype(int), unit="D")
    ).dt.date
    return out


def save_single_prediction_to_mysql(
    invoice_id: str,
    customer_id: str,
    invoice_date: date,
    due_date: date,
    invoice_amount: float,
    disputed: str,
    paperless_bill: str,
    prediction: dict[str, Any],
) -> None:
    """Persist a newly scored pending invoice and its ML prediction into MySQL."""
    engine = get_engine()
    payment_terms = max(1, (due_date - invoice_date).days)

    with engine.begin() as conn:
        exists = conn.execute(
            text("SELECT 1 FROM invoices WHERE invoice_id = :iid"),
            {"iid": invoice_id},
        ).fetchone()

        if not exists:
            conn.execute(
                text(
                    """
                    INSERT INTO invoices (
                        invoice_id, customer_id, invoice_date, due_date,
                        invoice_amount, payment_terms, disputed, paperless_bill, status
                    )
                    VALUES (
                        :iid, :cid, :inv_d, :due_d,
                        :amt, :terms, :disp, :pb, 'Pending'
                    )
                    """
                ),
                {
                    "iid": invoice_id,
                    "cid": customer_id,
                    "inv_d": invoice_date,
                    "due_d": due_date,
                    "amt": invoice_amount,
                    "terms": payment_terms,
                    "disp": disputed,
                    "pb": paperless_bill,
                },
            )

        conn.execute(
            text(
                """
                INSERT INTO predictions (
                    invoice_id, predicted_is_late, delay_probability,
                    predicted_delay_days, predicted_payment_date, risk_level, model_version
                )
                VALUES (
                    :iid, :is_late, :prob, :delay, :pay_d, :risk, 'streamlit_live_v1'
                )
                """
            ),
            {
                "iid": invoice_id,
                "is_late": prediction["predicted_is_late"],
                "prob": prediction["delay_probability"],
                "delay": prediction["predicted_delay_days"],
                "pay_d": prediction["predicted_payment_date"],
                "risk": prediction["risk_level"],
            },
        )
