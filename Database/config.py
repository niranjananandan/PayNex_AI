"""Centralized configuration and path management for PayNex_AI."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory (PayNex_AI/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present
load_dotenv(BASE_DIR / ".env")

# Directory paths
DATA_RAW_DIR = BASE_DIR / "Data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "Data" / "processed"
MODELS_DIR = BASE_DIR / "Models"
SQL_DIR = BASE_DIR / "Database"

# MySQL Database Settings
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_NAME = os.getenv("DB_NAME", "paynex_ai")
