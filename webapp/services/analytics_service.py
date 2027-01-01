"""Analytics service reading genuine project outputs and dataset aggregates."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd


logger = logging.getLogger(__name__)

# Feature explanations in plain language (non-causal)
FEATURE_EXPLANATIONS: dict[str, str] = {
    "Mental Fatigue Score": (
        "Self-reported mental fatigue (0–10) is by far the strongest predictive "
        "signal in the model. Shuffling it alone increases test MAE by ~0.1179."
    ),
    "Resource Allocation": (
        "Reflects assigned workload intensity (1–10). Higher allocations show a "
        "strong positive correlation with Burn Rate (r = +0.8563) in the dataset."
    ),
    "Designation": (
        "Job seniority level (0 = junior to 5 = senior). Mean Burn Rate rises "
        "monotonically across seniority levels in the historical data."
    ),
    "WFH Setup Available": (
        "Indicates whether a remote work setup is available. Employees without "
        "a WFH setup averaged 0.5178 vs. 0.3960 for those with one."
    ),
    "Gender": (
        "A minor predictive contributor once fatigue, workload, and seniority "
        "are accounted for. Retained for analysis transparency; not causal."
    ),
    "Join Month": (
        "Month extracted from Date of Joining (2008 cohort). Shows near-zero "
        "predictive impact and minimal linear correlation with Burn Rate."
    ),
    "Company Type": (
        "Distinguishes Service vs. Product organizations. Mean Burn Rate is "
        "nearly identical across both types (0.4526 vs. 0.4508)."
    ),
}

# Verified EDA plot catalog (mapped to actual files in outputs/eda/)
EDA_CHARTS: list[dict[str, str]] = [
    {
        "title": "Burn Rate Distribution",
        "filename": "01_burn_rate_histogram.png",
        "folder": "eda",
        "description": (
            "Burn Rate spans the full 0.0 to 1.0 range with an approximately "
            "symmetric distribution (mean = 0.452, median = 0.450, IQR = 0.31–0.59)."
        ),
    },
    {
        "title": "Burn Rate by Gender",
        "filename": "04_burn_rate_by_gender.png",
        "folder": "eda",
        "description": (
            "Average Burn Rate in the cleaned dataset is 0.4843 for Male employees "
            "(n = 10,277) compared with 0.4228 for Female employees (n = 11,349)."
        ),
    },
    {
        "title": "Burn Rate by Company Type",
        "filename": "05_burn_rate_by_company_type.png",
        "folder": "eda",
        "description": (
            "Burn Rate is nearly identical across company types: Service averages "
            "0.4526 (n = 14,124) and Product averages 0.4508 (n = 7,502)."
        ),
    },
    {
        "title": "Burn Rate by WFH Setup",
        "filename": "06_burn_rate_by_wfh.png",
        "folder": "eda",
        "description": (
            "Employees without a WFH setup average 0.5178 (n = 9,941) versus "
            "0.3960 (n = 11,685) for employees with a WFH setup available."
        ),
    },
    {
        "title": "Mental Fatigue vs Burn Rate",
        "filename": "09_mental_fatigue_vs_burn_rate.png",
        "folder": "eda",
        "description": (
            "Mental Fatigue Score exhibits the strongest linear relationship with "
            "Burn Rate (r = +0.9445), rising tightly together across the scale."
        ),
    },
    {
        "title": "Resource Allocation vs Burn Rate",
        "filename": "08_resource_allocation_vs_burn_rate.png",
        "folder": "eda",
        "description": (
            "Higher Resource Allocation correlates strongly with higher Burn Rate "
            "(r = +0.8563), increasing from mean 0.1376 at level 1 to 0.9042 at level 10."
        ),
    },
    {
        "title": "Burn Rate by Designation",
        "filename": "07_burn_rate_by_designation.png",
        "folder": "eda",
        "description": (
            "Seniority shows a strong positive trend (r = +0.7376), rising from "
            "0.1510 at Designation 0 to 0.8570 at Designation 5."
        ),
    },
    {
        "title": "Correlation Heatmap",
        "filename": "10_correlation_heatmap.png",
        "folder": "eda",
        "description": (
            "Pearson correlation matrix highlighting strong inter-correlations among "
            "Mental Fatigue Score, Resource Allocation, Designation, and Burn Rate."
        ),
    },
]


class AnalyticsService:
    """Loads and caches genuine metrics, feature importances, and dataset aggregates."""

    def __init__(
        self,
        evaluation_dir: Path,
        feature_importance_dir: Path,
        eda_dir: Path,
        dataset_path: Path,
    ) -> None:
        self.evaluation_dir = Path(evaluation_dir)
        self.feature_importance_dir = Path(feature_importance_dir)
        self.eda_dir = Path(eda_dir)
        self.dataset_path = Path(dataset_path)

        self._metrics_summary: dict[str, Any] = self._load_metrics_summary()
        self._cv_results: list[dict[str, Any]] = self._load_cv_results()
        self._permutation_importance: list[dict[str, Any]] = self._load_csv_rows(
            self.feature_importance_dir / "permutation_importance.csv",
            numeric_cols=("Mean_Importance_MAE", "Std_Importance_MAE"),
        )
        self._native_importance: list[dict[str, Any]] = self._load_csv_rows(
            self.feature_importance_dir / "native_feature_importance.csv",
            numeric_cols=("Importance",),
        )
        self._dataset_aggregates: dict[str, Any] | None = None

    def _load_metrics_summary(self) -> dict[str, Any]:
        path = self.evaluation_dir / "metrics_summary.json"
        if not path.exists():
            logger.warning("metrics_summary.json not found at %s", path)
            return {}
        try:
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            logger.exception("Failed to read metrics_summary.json")
            return {}

    def _load_cv_results(self) -> list[dict[str, Any]]:
        path = self.evaluation_dir / "cv_results.csv"
        return self._load_csv_rows(
            path,
            numeric_cols=(
                "CV MAE",
                "CV MAE Std",
                "CV RMSE",
                "CV RMSE Std",
                "CV R2",
                "CV R2 Std",
            ),
        )

    @staticmethod
    def _load_csv_rows(
        path: Path, numeric_cols: tuple[str, ...]
    ) -> list[dict[str, Any]]:
        if not path.exists():
            logger.warning("CSV file not found at %s", path)
            return []
        rows: list[dict[str, Any]] = []
        try:
            with path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    parsed: dict[str, Any] = dict(row)
                    for col in numeric_cols:
                        if col in parsed and parsed[col] != "":
                            parsed[col] = float(parsed[col])
                    rows.append(parsed)
        except Exception:
            logger.exception("Failed to read CSV %s", path)
        return rows

    def get_metrics_summary(self) -> dict[str, Any]:
        return dict(self._metrics_summary)

    def get_cv_results(self) -> list[dict[str, Any]]:
        return list(self._cv_results)

    def get_permutation_importance(self) -> list[dict[str, Any]]:
        enriched: list[dict[str, Any]] = []
        for idx, row in enumerate(self._permutation_importance, start=1):
            feature = row["Feature"]
            enriched.append(
                {
                    "rank": idx,
                    "feature": feature,
                    "mean_importance": float(row["Mean_Importance_MAE"]),
                    "std_importance": float(row["Std_Importance_MAE"]),
                    "explanation": FEATURE_EXPLANATIONS.get(feature, ""),
                }
            )
        return enriched

    def get_native_importance(self) -> list[dict[str, Any]]:
        enriched: list[dict[str, Any]] = []
        for idx, row in enumerate(self._native_importance, start=1):
            enriched.append(
                {
                    "rank": idx,
                    "feature": row["Feature"],
                    "importance": float(row["Importance"]),
                }
            )
        return enriched

    def get_eda_charts(self) -> list[dict[str, str]]:
        """Return only EDA chart entries whose image files exist on disk."""
        available = []
        for item in EDA_CHARTS:
            target = self.eda_dir / item["filename"]
            if target.exists():
                available.append(dict(item))
        return available

    def get_dataset_aggregates(self) -> dict[str, Any]:
        """Compute and cache real aggregate statistics from the Excel dataset."""
        if self._dataset_aggregates is not None:
            return self._dataset_aggregates

        if not self.dataset_path.exists():
            logger.warning("Dataset file not found at %s", self.dataset_path)
            self._dataset_aggregates = {}
            return self._dataset_aggregates

        try:
            df = pd.read_excel(self.dataset_path, sheet_name="in")
            clean = df.dropna(subset=["Burn Rate"]).copy()

            gender_grp = (
                clean.groupby("Gender")["Burn Rate"].mean().round(4).to_dict()
            )
            company_grp = (
                clean.groupby("Company Type")["Burn Rate"].mean().round(4).to_dict()
            )
            wfh_grp = (
                clean.groupby("WFH Setup Available")["Burn Rate"]
                .mean()
                .round(4)
                .to_dict()
            )
            designation_grp = (
                clean.groupby("Designation")["Burn Rate"].mean().round(4)
            )
            allocation_grp = (
                clean.groupby("Resource Allocation")["Burn Rate"].mean().round(4)
            )

            # Histogram bins for Burn Rate (10 bins: 0.0-0.1, ..., 0.9-1.0)
            counts, edges = pd.cut(
                clean["Burn Rate"],
                bins=[i / 10 for i in range(11)],
                include_lowest=True,
            ).value_counts().sort_index(), [i / 10 for i in range(11)]
            hist_labels = [f"{edges[i]:.1f}–{edges[i+1]:.1f}" for i in range(10)]
            hist_counts = [int(v) for v in counts.values]

            self._dataset_aggregates = {
                "cleaned_rows": int(len(clean)),
                "burn_rate_mean": round(float(clean["Burn Rate"].mean()), 4),
                "burn_rate_median": round(float(clean["Burn Rate"].median()), 4),
                "histogram": {
                    "labels": hist_labels,
                    "counts": hist_counts,
                },
                "by_gender": {
                    "labels": list(gender_grp.keys()),
                    "values": list(gender_grp.values()),
                },
                "by_company_type": {
                    "labels": list(company_grp.keys()),
                    "values": list(company_grp.values()),
                },
                "by_wfh": {
                    "labels": list(wfh_grp.keys()),
                    "values": list(wfh_grp.values()),
                },
                "by_designation": {
                    "labels": [f"Level {int(k)}" for k in designation_grp.index],
                    "values": [float(v) for v in designation_grp.values],
                },
                "by_resource_allocation": {
                    "labels": [f"{int(k)}" for k in allocation_grp.index],
                    "values": [float(v) for v in allocation_grp.values],
                },
            }
        except Exception:
            logger.exception("Failed to compute dataset aggregates")
            self._dataset_aggregates = {}

        return self._dataset_aggregates
