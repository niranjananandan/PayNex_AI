"""Feature engineering pipeline reading invoice & customer data from MySQL."""

import pandas as pd

from Database.config import DATA_PROCESSED_DIR
from Database.db import read_query

FEATURE_QUERY = """
SELECT
    i.invoice_id,
    i.customer_id,
    i.invoice_date,
    i.due_date,
    i.payment_date,
    i.invoice_amount,
    i.payment_terms,
    i.disputed,
    i.paperless_bill,
    i.status,
    i.delay_days,
    i.is_late,
    c.region,
    c.credit_limit
FROM invoices i
JOIN customers c ON i.customer_id = c.customer_id
ORDER BY i.invoice_date ASC, i.invoice_id ASC
"""

NON_FEATURE_COLS = [
    "invoice_id",
    "customer_id",
    "invoice_date",
    "due_date",
    "payment_date",
    "status",
    "delay_days",
    "is_late",
]


def build_features(save_csv: bool = False) -> pd.DataFrame:
    """Load invoices from MySQL and engineer leak-free features."""
    df = read_query(FEATURE_QUERY)
    if df.empty:
        raise ValueError("No records found in MySQL 'invoices' table. Run src.ingest first.")

    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["due_date"] = pd.to_datetime(df["due_date"])
    df["invoice_amount"] = df["invoice_amount"].astype(float)
    df["credit_limit"] = df["credit_limit"].astype(float)

    df = df.sort_values(["invoice_date", "invoice_id"]).reset_index(drop=True)

    # Calendar features
    df["invoice_month"] = df["invoice_date"].dt.month
    df["invoice_dayofweek"] = df["invoice_date"].dt.day_of_week
    df["is_quarter_end"] = df["invoice_date"].dt.is_quarter_end.astype(int)

    # Customer historical behavior using only prior invoices (shift(1) avoids leakage)
    grouped = df.groupby("customer_id", sort=False)

    df["cust_past_invoice_count"] = grouped.cumcount()
    df["cust_past_late_ratio"] = (
        grouped["is_late"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0.0)
    )
    df["cust_past_avg_delay"] = (
        grouped["delay_days"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0.0)
    )
    df["cust_past_avg_amount"] = (
        grouped["invoice_amount"].transform(lambda s: s.shift(1).expanding().mean())
    )
    df["cust_past_avg_amount"] = df["cust_past_avg_amount"].fillna(df["invoice_amount"])

    df["amount_to_cust_avg_ratio"] = df["invoice_amount"] / df["cust_past_avg_amount"].clip(lower=1.0)
    df["credit_utilization"] = df["invoice_amount"] / df["credit_limit"].clip(lower=1.0)

    # Binary and one-hot encodings
    df["disputed_flag"] = (df["disputed"] == "Yes").astype(int)
    df["paperless_flag"] = (df["paperless_bill"] == "Electronic").astype(int)

    region_dummies = pd.get_dummies(df["region"], prefix="region", dtype=int)
    df = pd.concat([df.drop(columns=["disputed", "paperless_bill", "region"]), region_dummies], axis=1)

    if save_csv:
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_PROCESSED_DIR / "features_dataset.csv", index=False)

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return ordered list of model input columns."""
    return [col for col in df.columns if col not in NON_FEATURE_COLS]


if __name__ == "__main__":
    data = build_features(save_csv=True)
    cols = get_feature_columns(data)
    print(f"Built feature dataset: {data.shape[0]} rows, {len(cols)} model features")
    print("Features:", cols)
