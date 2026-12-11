"""Data cleaning and MySQL ingestion pipeline for PayNex_AI."""

import argparse
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from Database.config import DATA_PROCESSED_DIR, DATA_RAW_DIR
from Database.db import get_engine, init_database

DEFAULT_RAW_FILE = DATA_RAW_DIR / "WA_Fn-UseC_-Accounts-Receivable.csv"

REQUIRED_COLUMNS = {
    "countryCode",
    "customerID",
    "invoiceNumber",
    "InvoiceDate",
    "DueDate",
    "InvoiceAmount",
    "Disputed",
    "SettledDate",
    "PaperlessBill",
    "DaysToSettle",
    "DaysLate",
}


def load_and_clean_raw_data(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read raw accounts receivable CSV and return cleaned (customers, invoices, full_df)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    # Drop duplicates and rows with missing critical values
    df = df.drop_duplicates(subset=["invoiceNumber"]).copy()
    df = df.dropna(subset=["customerID", "invoiceNumber", "InvoiceDate", "DueDate", "InvoiceAmount"])

    # Parse dates
    for col in ["InvoiceDate", "DueDate", "SettledDate", "PaperlessDate"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    df = df.dropna(subset=["InvoiceDate", "DueDate"]).copy()

    # Clean numeric & categorical fields
    df["InvoiceAmount"] = pd.to_numeric(df["InvoiceAmount"], errors="coerce")
    df = df[df["InvoiceAmount"] > 0].copy()

    df["payment_terms"] = (df["DueDate"] - df["InvoiceDate"]).dt.days.clip(lower=1)
    df["delay_days"] = pd.to_numeric(df["DaysLate"], errors="coerce").fillna(0).astype(int)
    df["is_late"] = (df["delay_days"] > 0).astype(int)
    df["status"] = df["SettledDate"].apply(lambda x: "Paid" if pd.notna(x) else "Pending")
    df["Disputed"] = df["Disputed"].astype(str).str.strip().where(lambda s: s.isin(["Yes", "No"]), "No")
    df["PaperlessBill"] = (
        df["PaperlessBill"]
        .astype(str)
        .str.strip()
        .where(lambda s: s.isin(["Paper", "Electronic"]), "Paper")
    )

    # Build normalized customers DataFrame
    cust_agg = (
        df.groupby("customerID", as_index=False)
        .agg(
            countryCode=("countryCode", "first"),
            max_amount=("InvoiceAmount", "max"),
        )
    )
    customers_df = pd.DataFrame(
        {
            "customer_id": cust_agg["customerID"].astype(str).str.strip(),
            "customer_name": "Customer " + cust_agg["customerID"].astype(str).str.strip(),
            "industry": "B2B Enterprise",
            "region": "Region-" + cust_agg["countryCode"].astype(str),
            "credit_limit": (cust_agg["max_amount"] * 3.0).round(-2).clip(lower=500.0),
        }
    )

    # Build normalized invoices DataFrame
    invoices_df = pd.DataFrame(
        {
            "invoice_id": df["invoiceNumber"].astype(str).str.strip(),
            "customer_id": df["customerID"].astype(str).str.strip(),
            "invoice_date": df["InvoiceDate"].dt.date,
            "due_date": df["DueDate"].dt.date,
            "payment_date": df["SettledDate"].dt.date,
            "invoice_amount": df["InvoiceAmount"].round(2),
            "currency": "USD",
            "payment_terms": df["payment_terms"].astype(int),
            "disputed": df["Disputed"],
            "paperless_bill": df["PaperlessBill"],
            "status": df["status"],
            "delay_days": df["delay_days"],
            "is_late": df["is_late"],
        }
    )

    return customers_df, invoices_df, df


def ingest_to_mysql(customers_df: pd.DataFrame, invoices_df: pd.DataFrame) -> None:
    """Load cleaned customers and invoices DataFrames into MySQL."""
    engine = get_engine()

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM predictions"))
        conn.execute(text("DELETE FROM invoices"))
        conn.execute(text("DELETE FROM customers"))

    customers_df.to_sql(
        "customers", con=engine, if_exists="append", index=False, method="multi", chunksize=500
    )
    invoices_df.to_sql(
        "invoices", con=engine, if_exists="append", index=False, method="multi", chunksize=500
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw invoice CSV and load into MySQL.")
    parser.add_argument("--file", type=Path, default=DEFAULT_RAW_FILE, help="Path to raw CSV file")
    args = parser.parse_args()

    print(f"Reading raw dataset from: {args.file}")
    customers_df, invoices_df, _ = load_and_clean_raw_data(args.file)
    print(f"Cleaned {len(customers_df)} customers and {len(invoices_df)} invoices.")

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    processed_path = DATA_PROCESSED_DIR / "cleaned_invoices.csv"
    invoices_df.to_csv(processed_path, index=False)
    print(f"Saved cleaned CSV to: {processed_path}")

    init_database()
    ingest_to_mysql(customers_df, invoices_df)
    print("Success: Data loaded into MySQL tables 'customers' and 'invoices'.")


if __name__ == "__main__":
    main()
