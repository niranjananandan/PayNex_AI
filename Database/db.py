"""MySQL database utilities for PayNex_AI using SQLAlchemy and PyMySQL."""

from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from Database.config import DB_HOST, DB_NAME, DB_PASSWORD, DB_PORT, DB_USER, SQL_DIR


def _build_connection_url(include_db: bool = True) -> str:
    """Build a SQLAlchemy MySQL+PyMySQL connection URL with escaped credentials."""
    encoded_user = quote_plus(DB_USER)
    encoded_password = quote_plus(DB_PASSWORD)
    db_part = f"/{DB_NAME}" if include_db else ""
    return (
        f"mysql+pymysql://{encoded_user}:{encoded_password}"
        f"@{DB_HOST}:{DB_PORT}{db_part}?charset=utf8mb4"
    )


def get_server_engine() -> Engine:
    """Return a SQLAlchemy engine connected to the MySQL server (no default DB)."""
    return create_engine(_build_connection_url(include_db=False), pool_pre_ping=True)


def get_engine() -> Engine:
    """Return a SQLAlchemy engine connected to the configured PayNex_AI database."""
    return create_engine(_build_connection_url(include_db=True), pool_pre_ping=True)


def _split_sql_statements(sql_content: str) -> list[str]:
    """Strip single-line SQL comments and split into executable statements."""
    cleaned_lines = [
        line for line in sql_content.splitlines() if not line.strip().startswith("--")
    ]
    cleaned_sql = "\n".join(cleaned_lines)
    return [stmt.strip() for stmt in cleaned_sql.split(";") if stmt.strip()]


def execute_sql_file(sql_file: Path, use_server_engine: bool = False) -> None:
    """Execute all statements in a .sql file inside a transaction."""
    if not sql_file.exists():
        raise FileNotFoundError(f"SQL file not found: {sql_file}")

    sql_content = sql_file.read_text(encoding="utf-8")
    statements = _split_sql_statements(sql_content)
    engine = get_server_engine() if use_server_engine else get_engine()

    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))


def init_database(reset: bool = False) -> None:
    """Create the MySQL database, tables, and analytical views."""
    if reset:
        engine = get_engine()
        with engine.begin() as conn:
            conn.execute(
                text("DROP TABLE IF EXISTS predictions, invoices, customers, cashflow_forecasts")
            )
    execute_sql_file(SQL_DIR / "schema.sql", use_server_engine=True)
    execute_sql_file(SQL_DIR / "views.sql", use_server_engine=False)


def test_connection() -> bool:
    """Verify connectivity to the MySQL database."""
    engine = get_engine()
    with engine.connect() as conn:
        result = conn.execute(text("SELECT 1")).scalar()
        return result == 1


def read_query(query: str, params: Optional[dict[str, Any]] = None) -> pd.DataFrame:
    """Execute a parameterized SELECT query and return a DataFrame."""
    engine = get_engine()
    with engine.connect() as conn:
        return pd.read_sql(text(query), conn, params=params)


if __name__ == "__main__":
    print(f"Initializing MySQL database '{DB_NAME}' on {DB_HOST}:{DB_PORT}...")
    init_database()
    if test_connection():
        print("Success: MySQL database, tables, and views are ready.")
    else:
        print("Warning: Database initialized, but connection check returned unexpected result.")
