"""Integration and unit tests for the Employee Burnout Prediction System."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


# Ensure webapp/ is importable when pytest runs from either root or webapp/
WEBAPP_DIR = Path(__file__).resolve().parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from app import create_app  # noqa: E402
from config import TestConfig  # noqa: E402
from services.model_service import EXPECTED_FEATURES  # noqa: E402


VALID_PAYLOAD = {
    "date_of_joining": "2008-07-15",
    "gender": "Female",
    "company_type": "Service",
    "wfh_setup": "Yes",
    "designation": "2",
    "resource_allocation": "4.0",
    "mental_fatigue_score": "5.9",
}


@pytest.fixture()
def app(tmp_path):
    """Create a fresh Flask app instance using an isolated SQLite DB."""

    class IsolatedTestConfig(TestConfig):
        DATABASE_PATH = tmp_path / "test_history.db"

    flask_app = create_app(IsolatedTestConfig)
    return flask_app


@pytest.fixture()
def client(app):
    return app.test_client()


def test_app_startup_and_model_loaded(app):
    """1 & 8: Application starts and loads the actual saved joblib pipeline."""
    model_service = app.extensions["model_service"]
    assert model_service.is_loaded is True
    assert model_service.expected_features == EXPECTED_FEATURES
    assert model_service.get_model_metadata()["estimator_type"] == "GradientBoostingRegressor"


def test_health_endpoint(client):
    """Health endpoint confirms model readiness and exact feature order."""
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["expected_features"] == EXPECTED_FEATURES


def test_dashboard_route(client):
    """2: Dashboard loads and renders real project metrics."""
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "Employee Burnout Prediction System" in body
    assert "0.04699" in body
    assert "0.05998" in body
    assert "0.90554" in body
    assert "22,750" in body


def test_predict_page_get(client):
    """3: Prediction page renders form fields and constraints."""
    resp = client.get("/predict")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    for field in [
        "date_of_joining",
        "gender",
        "company_type",
        "wfh_setup",
        "designation",
        "resource_allocation",
        "mental_fatigue_score",
    ]:
        assert f'name="{field}"' in body


def test_valid_prediction_submission_and_range(client, app):
    """4 & 9: Valid form submission produces a real prediction inside [0, 1]."""
    resp = client.post("/predict", data=VALID_PAYLOAD)
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "Prediction Result" in body
    assert "not a medical diagnosis" in body.lower()

    # Cross-check exact value returned by the model service directly
    model_service = app.extensions["model_service"]
    direct = model_service.predict(
        {
            "Designation": 2,
            "Resource Allocation": 4.0,
            "Mental Fatigue Score": 5.9,
            "Join Month": 7,
            "Gender": "Female",
            "Company Type": "Service",
            "WFH Setup Available": "Yes",
        }
    )
    assert 0.0 <= direct["predicted_burn_rate"] <= 1.0
    assert f"{direct['predicted_burn_rate']:.4f}" in body


def test_extreme_profiles_stay_in_bounds(app):
    """9: Low and high edge profiles yield sensible predictions within [0, 1]."""
    model_service = app.extensions["model_service"]
    low = model_service.predict(
        {
            "Designation": 0,
            "Resource Allocation": 1.0,
            "Mental Fatigue Score": 0.0,
            "Join Month": 6,
            "Gender": "Female",
            "Company Type": "Product",
            "WFH Setup Available": "Yes",
        }
    )
    high = model_service.predict(
        {
            "Designation": 5,
            "Resource Allocation": 10.0,
            "Mental Fatigue Score": 10.0,
            "Join Month": 1,
            "Gender": "Male",
            "Company Type": "Service",
            "WFH Setup Available": "No",
        }
    )
    assert 0.0 <= low["predicted_burn_rate"] <= 1.0
    assert 0.0 <= high["predicted_burn_rate"] <= 1.0
    assert high["predicted_burn_rate"] > low["predicted_burn_rate"]


def test_missing_input_handling(client):
    """5: Missing required fields return HTTP 400 with clear validation errors."""
    resp = client.post("/predict", data={"gender": "Female"})
    assert resp.status_code == 400
    body = resp.get_data(as_text=True)
    assert "Date of Joining is required." in body
    assert "Company Type is required." in body
    assert "Designation is required." in body
    assert "Resource Allocation is required." in body
    assert "Mental Fatigue Score is required." in body


def test_invalid_numeric_inputs(client):
    """6: Non-numeric strings in numeric fields are rejected cleanly."""
    bad = dict(VALID_PAYLOAD)
    bad["designation"] = "senior"
    bad["resource_allocation"] = "high"
    bad["mental_fatigue_score"] = "abc"
    resp = client.post("/predict", data=bad)
    assert resp.status_code == 400
    body = resp.get_data(as_text=True)
    assert "Designation must be a valid number." in body
    assert "Resource Allocation must be a valid number." in body
    assert "Mental Fatigue Score must be a valid number." in body


def test_out_of_range_inputs(client):
    """7: Out-of-range numeric values and invalid categories are rejected."""
    bad = dict(VALID_PAYLOAD)
    bad["designation"] = "8"
    bad["resource_allocation"] = "15"
    bad["mental_fatigue_score"] = "-1"
    bad["gender"] = "Unknown"
    resp = client.post("/predict", data=bad)
    assert resp.status_code == 400
    body = resp.get_data(as_text=True)
    assert "Designation must be between 0 and 5." in body
    assert "Resource Allocation must be between 1 and 10." in body
    assert "Mental Fatigue Score must be between 0 and 10." in body
    assert "Gender must be one of:" in body


def test_analytics_page(client):
    """10: Analytics page renders real EDA image links and charts."""
    resp = client.get("/analytics")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "Workforce Wellness Analytics" in body
    assert "01_burn_rate_histogram.png" in body
    assert "10_correlation_heatmap.png" in body


def test_output_image_serving_and_allowlist(client):
    """Verify real PNGs are served and disallowed folders/extensions return 404."""
    ok = client.get("/outputs/eda/01_burn_rate_histogram.png")
    assert ok.status_code == 200
    assert ok.content_type == "image/png"

    blocked_folder = client.get("/outputs/models/best_burnout_model.joblib")
    assert blocked_folder.status_code == 404

    blocked_ext = client.get("/outputs/evaluation/metrics_summary.json")
    assert blocked_ext.status_code == 404


def test_feature_importance_page(client):
    """11: Feature importance page renders verified permutation importance values."""
    resp = client.get("/feature-importance")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "Mental Fatigue Score" in body
    assert "0.11788" in body
    assert "0.03482" in body
    assert "does" in body and "causation" in body.lower()


def test_recommendations_and_about_pages(client):
    """Recommendations and About pages load cleanly with GitHub link."""
    rec = client.get("/recommendations")
    assert rec.status_code == 200
    assert "Monitor Excessive Workload" in rec.get_data(as_text=True)

    about = client.get("/about")
    assert about.status_code == 200
    about_body = about.get_data(as_text=True)
    assert "https://github.com/shrutiscoding/Employee-Burnout-Analysis" in about_body
    assert "Gradient Boosting" in about_body


def test_prediction_history_record_and_clear(client, app):
    """12: History records anonymous predictions and supports clearing."""
    history_service = app.extensions["history_service"]
    assert history_service.get_count() == 0

    post_resp = client.post("/predict", data=VALID_PAYLOAD)
    assert post_resp.status_code == 200
    assert history_service.get_count() == 1

    hist_resp = client.get("/history")
    assert hist_resp.status_code == 200
    hist_body = hist_resp.get_data(as_text=True)
    assert "Anonymous Prediction History" in hist_body
    assert "Female" not in hist_body  # No demographic PII stored/shown in history

    clear_resp = client.post("/history/clear", follow_redirects=True)
    assert clear_resp.status_code == 200
    assert history_service.get_count() == 0
    assert "No Predictions Logged Yet" in clear_resp.get_data(as_text=True)


def test_404_error_page(client):
    """13: Unknown routes return custom 404 page without tracebacks."""
    resp = client.get("/this-page-does-not-exist")
    assert resp.status_code == 404
    body = resp.get_data(as_text=True)
    assert "Page Not Found" in body
    assert "Traceback" not in body
