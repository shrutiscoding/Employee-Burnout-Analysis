"""Model loading, input validation, prediction, and interpretation service."""

from __future__ import annotations

import logging
import math
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


logger = logging.getLogger(__name__)


def _get_runtime_versions() -> dict[str, str]:
    """Safely collect installed ML runtime versions for startup diagnostics."""
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "scipy", "sklearn", "joblib", "pandas"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except Exception as exc:
            versions[pkg] = f"unavailable ({type(exc).__name__})"
    return versions

# Exact input schema verified from models/best_burnout_model.joblib
EXPECTED_FEATURES: list[str] = [
    "Designation",
    "Resource Allocation",
    "Mental Fatigue Score",
    "Join Month",
    "Gender",
    "Company Type",
    "WFH Setup Available",
]

VALID_GENDERS: tuple[str, ...] = ("Female", "Male")
VALID_COMPANY_TYPES: tuple[str, ...] = ("Product", "Service")
VALID_WFH_OPTIONS: tuple[str, ...] = ("No", "Yes")

FIELD_RANGES: dict[str, tuple[float, float]] = {
    "Designation": (0, 5),
    "Resource Allocation": (1.0, 10.0),
    "Mental Fatigue Score": (0.0, 10.0),
    "Join Month": (1, 12),
}


class ModelLoadError(RuntimeError):
    """Raised when the trained model pipeline cannot be loaded."""


class ValidationError(ValueError):
    """Raised when prediction form inputs fail validation."""

    def __init__(self, errors: dict[str, str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors.values()))


class BurnoutModelService:
    """Loads the saved scikit-learn pipeline once and serves validated predictions."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self._pipeline: Any = None
        self._load_error: str | None = None
        self._load_model()

    def _load_model(self) -> None:
        resolved_path = self.model_path.resolve(strict=False)
        env_override = bool(os.environ.get("BURNOUT_MODEL_PATH"))
        exists = resolved_path.exists()
        is_file = resolved_path.is_file() if exists else False
        readable = os.access(resolved_path, os.R_OK) if exists else False
        size_bytes = resolved_path.stat().st_size if is_file else None
        versions = _get_runtime_versions()

        # Emit startup diagnostics directly to stderr so Gunicorn/Render captures them
        logger.info(
            "Model load diagnostics | path=%s | env_override=%s | exists=%s | "
            "is_file=%s | readable=%s | size_bytes=%s | versions=%s",
            resolved_path,
            env_override,
            exists,
            is_file,
            readable,
            size_bytes,
            versions,
        )

        if not exists or not is_file:
            self._pipeline = None
            self._load_error = "Trained model file could not be found."
            logger.error(
                "Model load failed: path does not exist or is not a file (%s)",
                resolved_path,
            )
            print(
                f"[MODEL_LOAD_ERROR] Model file missing or not a file: {resolved_path}",
                file=sys.stderr,
                flush=True,
            )
            return

        if not readable:
            self._pipeline = None
            self._load_error = "Trained model file is not readable."
            logger.error("Model load failed: file not readable (%s)", resolved_path)
            print(
                f"[MODEL_LOAD_ERROR] Model file is not readable: {resolved_path}",
                file=sys.stderr,
                flush=True,
            )
            return

        try:
            pipeline = joblib.load(resolved_path)
            if not hasattr(pipeline, "predict"):
                raise ModelLoadError("Loaded object does not implement predict().")

            if hasattr(pipeline, "feature_names_in_"):
                model_features = list(pipeline.feature_names_in_)
                if model_features != EXPECTED_FEATURES:
                    raise ModelLoadError(
                        f"Feature mismatch: expected {EXPECTED_FEATURES}, "
                        f"got {model_features}."
                    )

            self._pipeline = pipeline
            self._load_error = None
            logger.info("Loaded burnout model pipeline from %s", resolved_path.name)
        except Exception as exc:
            self._pipeline = None
            # Keep user-facing error generic; never expose paths or tracebacks in HTTP responses.
            self._load_error = "Failed to load the trained prediction model."
            tb = traceback.format_exc()
            logger.exception(
                "Error loading model from %s | exception_type=%s | message=%s | versions=%s",
                resolved_path,
                type(exc).__name__,
                exc,
                versions,
            )
            print(
                f"[MODEL_LOAD_ERROR] path={resolved_path} "
                f"exception_type={type(exc).__name__} message={exc} "
                f"versions={versions}\n{tb}",
                file=sys.stderr,
                flush=True,
            )

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def expected_features(self) -> list[str]:
        if self._pipeline is not None and hasattr(self._pipeline, "feature_names_in_"):
            return list(self._pipeline.feature_names_in_)
        return list(EXPECTED_FEATURES)

    def get_model_metadata(self) -> dict[str, Any]:
        """Return safe, non-sensitive metadata about the loaded model."""
        meta: dict[str, Any] = {
            "is_loaded": self.is_loaded,
            "pipeline_type": type(self._pipeline).__name__ if self._pipeline else None,
            "estimator_type": None,
            "expected_features": self.expected_features,
            "valid_genders": list(VALID_GENDERS),
            "valid_company_types": list(VALID_COMPANY_TYPES),
            "valid_wfh_options": list(VALID_WFH_OPTIONS),
            "field_ranges": FIELD_RANGES,
        }
        if self._pipeline is not None and hasattr(self._pipeline, "named_steps"):
            model_step = self._pipeline.named_steps.get("model")
            if model_step is not None:
                meta["estimator_type"] = type(model_step).__name__
        return meta

    def validate_and_parse(self, raw_data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        """Validate raw form data and convert fields to exact model input types.

        Returns a tuple of (cleaned_features_dict, display_meta_dict).
        Raises ValidationError if any field is missing or invalid.
        """
        errors: dict[str, str] = {}

        # Date of Joining -> Join Month (1-12)
        doj_raw = str(raw_data.get("date_of_joining", "")).strip()
        join_month: int | None = None
        if not doj_raw:
            errors["date_of_joining"] = "Date of Joining is required."
        else:
            try:
                parsed_date = datetime.strptime(doj_raw, "%Y-%m-%d")
                join_month = parsed_date.month
            except ValueError:
                errors["date_of_joining"] = "Enter a valid date in YYYY-MM-DD format."

        # Gender
        gender = str(raw_data.get("gender", "")).strip()
        if not gender:
            errors["gender"] = "Gender is required."
        elif gender not in VALID_GENDERS:
            errors["gender"] = f"Gender must be one of: {', '.join(VALID_GENDERS)}."

        # Company Type
        company_type = str(raw_data.get("company_type", "")).strip()
        if not company_type:
            errors["company_type"] = "Company Type is required."
        elif company_type not in VALID_COMPANY_TYPES:
            errors["company_type"] = (
                f"Company Type must be one of: {', '.join(VALID_COMPANY_TYPES)}."
            )

        # WFH Setup Available
        wfh_setup = str(raw_data.get("wfh_setup", "")).strip()
        if not wfh_setup:
            errors["wfh_setup"] = "WFH Setup Available is required."
        elif wfh_setup not in VALID_WFH_OPTIONS:
            errors["wfh_setup"] = (
                f"WFH Setup Available must be one of: {', '.join(VALID_WFH_OPTIONS)}."
            )

        # Designation (integer 0 to 5)
        designation = self._parse_numeric(
            raw_data.get("designation", ""),
            field_key="designation",
            label="Designation",
            min_val=0,
            max_val=5,
            integer_only=True,
            errors=errors,
        )

        # Resource Allocation (float 1.0 to 10.0)
        resource_allocation = self._parse_numeric(
            raw_data.get("resource_allocation", ""),
            field_key="resource_allocation",
            label="Resource Allocation",
            min_val=1.0,
            max_val=10.0,
            integer_only=False,
            errors=errors,
        )

        # Mental Fatigue Score (float 0.0 to 10.0)
        mental_fatigue = self._parse_numeric(
            raw_data.get("mental_fatigue_score", ""),
            field_key="mental_fatigue_score",
            label="Mental Fatigue Score",
            min_val=0.0,
            max_val=10.0,
            integer_only=False,
            errors=errors,
        )

        if errors:
            raise ValidationError(errors)

        cleaned = {
            "Designation": int(designation),  # type: ignore[arg-type]
            "Resource Allocation": float(resource_allocation),  # type: ignore[arg-type]
            "Mental Fatigue Score": float(mental_fatigue),  # type: ignore[arg-type]
            "Join Month": int(join_month),  # type: ignore[arg-type]
            "Gender": gender,
            "Company Type": company_type,
            "WFH Setup Available": wfh_setup,
        }
        display_meta = {
            "Date of Joining": doj_raw,
            "Join Month": int(join_month),  # type: ignore[arg-type]
        }
        return cleaned, display_meta

    @staticmethod
    def _parse_numeric(
        value: Any,
        field_key: str,
        label: str,
        min_val: float,
        max_val: float,
        integer_only: bool,
        errors: dict[str, str],
    ) -> float | int | None:
        raw = str(value).strip()
        if raw == "":
            errors[field_key] = f"{label} is required."
            return None

        try:
            num = float(raw)
        except ValueError:
            errors[field_key] = f"{label} must be a valid number."
            return None

        if not math.isfinite(num):
            errors[field_key] = f"{label} must be a finite number."
            return None

        if integer_only and not num.is_integer():
            errors[field_key] = f"{label} must be a whole number between {int(min_val)} and {int(max_val)}."
            return None

        if num < min_val or num > max_val:
            if integer_only:
                errors[field_key] = f"{label} must be between {int(min_val)} and {int(max_val)}."
            else:
                errors[field_key] = f"{label} must be between {min_val:g} and {max_val:g}."
            return None

        return int(num) if integer_only else num

    def predict(self, cleaned_features: dict[str, Any]) -> dict[str, Any]:
        """Run the loaded pipeline on a single validated feature dictionary."""
        if not self.is_loaded:
            raise ModelLoadError(self._load_error or "Model is not available.")

        input_df = pd.DataFrame(
            [[cleaned_features[col] for col in EXPECTED_FEATURES]],
            columns=EXPECTED_FEATURES,
        )
        # Ensure exact expected dtypes
        input_df["Designation"] = input_df["Designation"].astype("int64")
        input_df["Resource Allocation"] = input_df["Resource Allocation"].astype("float64")
        input_df["Mental Fatigue Score"] = input_df["Mental Fatigue Score"].astype("float64")
        input_df["Join Month"] = input_df["Join Month"].astype("int64")

        raw_prediction = float(self._pipeline.predict(input_df)[0])
        bounded_prediction = max(0.0, min(1.0, raw_prediction))
        rounded_prediction = round(bounded_prediction, 4)

        interpretation = self.interpret_burn_rate(rounded_prediction, cleaned_features)

        return {
            "predicted_burn_rate": rounded_prediction,
            "raw_model_output": round(raw_prediction, 4),
            "was_clipped": abs(raw_prediction - bounded_prediction) > 1e-9,
            "percentage": round(rounded_prediction * 100, 1),
            "inputs": cleaned_features,
            **interpretation,
        }

    @staticmethod
    def interpret_burn_rate(
        burn_rate: float, features: dict[str, Any]
    ) -> dict[str, Any]:
        """Provide illustrative, non-diagnostic interpretation and supportive actions."""
        if burn_rate < 0.35:
            category = "Low"
            badge_class = "success"
            summary = (
                "The estimated Burn Rate falls in the lower illustrative range. "
                "Current work-related inputs are associated with lower burnout risk "
                "patterns in the historical dataset."
            )
            suggested_action = (
                "Maintain sustainable workload pacing, regular breaks, and open "
                "well-being check-ins."
            )
            actions = [
                "Continue encouraging healthy work-life boundaries and scheduled breaks.",
                "Maintain clear workload expectations and realistic sprint or project goals.",
                "Keep confidential feedback channels open so early fatigue signals are heard.",
            ]
        elif burn_rate < 0.65:
            category = "Moderate"
            badge_class = "warning"
            summary = (
                "The estimated Burn Rate falls in the moderate illustrative range. "
                "Reviewing workload, fatigue levels, and available support may help "
                "prevent sustained strain."
            )
            suggested_action = (
                "Review workload, mental fatigue and employee support needs."
            )
            actions = [
                "Check whether current Resource Allocation aligns with sustainable capacity.",
                "Schedule a supportive 1-on-1 check-in focused on blockers and pacing.",
                "Share information on flexible work arrangements and employee assistance resources.",
            ]
        else:
            category = "High"
            badge_class = "danger"
            summary = (
                "The estimated Burn Rate falls in the higher illustrative range. "
                "In the historical dataset, profiles with similar fatigue and workload "
                "inputs tended to show elevated Burn Rate values."
            )
            suggested_action = (
                "Prioritize immediate, supportive workload review and share well-being "
                "and EAP support options."
            )
            actions = [
                "Temporarily rebalance tasks and cap extended high-allocation periods.",
                "Offer confidential access to mental health and Employee Assistance Programs (EAP).",
                "Encourage restorative time off and evaluate remote/hybrid setup support.",
            ]

        # Tailor one extra supportive note if WFH is No and rate is moderate/high
        if features.get("WFH Setup Available") == "No" and burn_rate >= 0.35:
            actions.append(
                "Explore whether flexible or hybrid work-from-home setup support is feasible."
            )

        return {
            "category": category,
            "badge_class": badge_class,
            "interpretation": summary,
            "suggested_action": suggested_action,
            "support_actions": actions,
            "threshold_note": (
                "Category thresholds (Low: < 0.35, Moderate: 0.35–0.64, High: ≥ 0.65) "
                "are illustrative, application-defined bands and are not medically "
                "validated diagnostic cutoffs."
            ),
            "disclaimer": (
                "This prediction is an indicative machine learning estimate based on "
                "available work-related data. It is not a medical diagnosis or a "
                "definitive assessment of an employee's mental health."
            ),
        }
