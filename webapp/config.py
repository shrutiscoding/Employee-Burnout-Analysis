"""Configuration for the Employee Burnout Prediction System Flask app."""

from __future__ import annotations

import os
import secrets
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent


class Config:
    """Base application configuration."""

    # Load secret key from environment or generate an ephemeral key for local sessions.
    SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    DEBUG = os.environ.get("FLASK_DEBUG", "false").lower() in {"1", "true", "yes"}
    TESTING = False

    # Reliable absolute paths derived from this file's location.
    MODEL_PATH = Path(
        os.environ.get(
            "BURNOUT_MODEL_PATH",
            str(PROJECT_ROOT / "models" / "best_burnout_model.joblib"),
        )
    )
    DATASET_PATH = PROJECT_ROOT / "dataset" / "2.Dataset_Workforce Wellness Analytics.xlsx"
    OUTPUTS_DIR = PROJECT_ROOT / "outputs"
    EVALUATION_DIR = OUTPUTS_DIR / "evaluation"
    EDA_DIR = OUTPUTS_DIR / "eda"
    FEATURE_IMPORTANCE_DIR = OUTPUTS_DIR / "feature_importance"

    DATABASE_DIR = BASE_DIR / "database"
    DATABASE_PATH = Path(
        os.environ.get("HISTORY_DB_PATH", str(DATABASE_DIR / "history.db"))
    )

    # Project metadata
    APP_NAME = "Employee Burnout Prediction System"
    APP_SUBTITLE = "Machine Learning Powered Employee Wellness Analytics"
    GITHUB_REPO_URL = "https://github.com/shrutiscoding/Employee-Burnout-Analysis"

    # Security defaults
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    MAX_CONTENT_LENGTH = 1 * 1024 * 1024  # 1 MB


class TestConfig(Config):
    """Testing configuration using an isolated database path."""

    TESTING = True
    DEBUG = False
