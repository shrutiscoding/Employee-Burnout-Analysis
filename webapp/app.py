"""Flask web application for the Employee Burnout Prediction System."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)

from config import Config
from services.analytics_service import AnalyticsService
from services.history_service import HistoryService
from services.model_service import (
    BurnoutModelService,
    ModelLoadError,
    ValidationError,
    VALID_COMPANY_TYPES,
    VALID_GENDERS,
    VALID_WFH_OPTIONS,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
    force=True,
)
logger = logging.getLogger(__name__)


def create_app(config_class: type[Config] = Config) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Instantiate services once at startup (model is never reloaded per request)
    model_service = BurnoutModelService(Path(app.config["MODEL_PATH"]))
    analytics_service = AnalyticsService(
        evaluation_dir=Path(app.config["EVALUATION_DIR"]),
        feature_importance_dir=Path(app.config["FEATURE_IMPORTANCE_DIR"]),
        eda_dir=Path(app.config["EDA_DIR"]),
        dataset_path=Path(app.config["DATASET_PATH"]),
    )
    history_service = HistoryService(Path(app.config["DATABASE_PATH"]))

    # Store references on app.extensions for clean access in tests and routes
    app.extensions["model_service"] = model_service
    app.extensions["analytics_service"] = analytics_service
    app.extensions["history_service"] = history_service

    allowed_output_dirs: dict[str, Path] = {
        "eda": Path(app.config["EDA_DIR"]).resolve(),
        "evaluation": Path(app.config["EVALUATION_DIR"]).resolve(),
        "feature_importance": Path(app.config["FEATURE_IMPORTANCE_DIR"]).resolve(),
    }

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {
            "app_name": app.config["APP_NAME"],
            "app_subtitle": app.config["APP_SUBTITLE"],
            "github_repo_url": app.config["GITHUB_REPO_URL"],
            "model_loaded": model_service.is_loaded,
            "active_endpoint": request.endpoint or "",
        }

    @app.after_request
    def apply_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    @app.route("/")
    def index():
        summary = analytics_service.get_metrics_summary()
        cv_results = analytics_service.get_cv_results()
        top_features = analytics_service.get_permutation_importance()[:5]
        history_summary = history_service.get_summary()
        return render_template(
            "index.html",
            summary=summary,
            cv_results=cv_results,
            top_features=top_features,
            history_summary=history_summary,
            model_meta=model_service.get_model_metadata(),
        )

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        form_values = {
            "date_of_joining": request.form.get("date_of_joining", "2008-07-01"),
            "gender": request.form.get("gender", ""),
            "company_type": request.form.get("company_type", ""),
            "wfh_setup": request.form.get("wfh_setup", ""),
            "designation": request.form.get("designation", ""),
            "resource_allocation": request.form.get("resource_allocation", ""),
            "mental_fatigue_score": request.form.get("mental_fatigue_score", ""),
        }
        errors: dict[str, str] = {}

        if request.method == "POST":
            if not model_service.is_loaded:
                flash(
                    "The prediction model is currently unavailable. Please contact the administrator.",
                    "danger",
                )
                return (
                    render_template(
                        "predict.html",
                        form_values=form_values,
                        errors=errors,
                        valid_genders=VALID_GENDERS,
                        valid_company_types=VALID_COMPANY_TYPES,
                        valid_wfh_options=VALID_WFH_OPTIONS,
                    ),
                    503,
                )

            try:
                cleaned_features, display_meta = model_service.validate_and_parse(
                    dict(request.form)
                )
                result = model_service.predict(cleaned_features)
                result["display_meta"] = display_meta

                # Persist ONLY anonymous minimal record (timestamp, burn rate, category)
                record_id = history_service.record_prediction(
                    result["predicted_burn_rate"], result["category"]
                )
                result["history_id"] = record_id

                return render_template("result.html", result=result)
            except ValidationError as exc:
                errors = exc.errors
                return (
                    render_template(
                        "predict.html",
                        form_values=form_values,
                        errors=errors,
                        valid_genders=VALID_GENDERS,
                        valid_company_types=VALID_COMPANY_TYPES,
                        valid_wfh_options=VALID_WFH_OPTIONS,
                    ),
                    400,
                )
            except ModelLoadError:
                logger.exception("Prediction failed because model is unavailable.")
                flash("Unable to generate a prediction right now.", "danger")
                return (
                    render_template(
                        "predict.html",
                        form_values=form_values,
                        errors=errors,
                        valid_genders=VALID_GENDERS,
                        valid_company_types=VALID_COMPANY_TYPES,
                        valid_wfh_options=VALID_WFH_OPTIONS,
                    ),
                    503,
                )

        return render_template(
            "predict.html",
            form_values=form_values,
            errors=errors,
            valid_genders=VALID_GENDERS,
            valid_company_types=VALID_COMPANY_TYPES,
            valid_wfh_options=VALID_WFH_OPTIONS,
        )

    @app.route("/analytics")
    def analytics():
        summary = analytics_service.get_metrics_summary()
        eda_charts = analytics_service.get_eda_charts()
        aggregates = analytics_service.get_dataset_aggregates()
        return render_template(
            "analytics.html",
            summary=summary,
            eda_charts=eda_charts,
            aggregates=aggregates,
        )

    @app.route("/feature-importance")
    def feature_importance():
        perm_all = analytics_service.get_permutation_importance()
        perm_top5 = perm_all[:5]
        native_all = analytics_service.get_native_importance()
        summary = analytics_service.get_metrics_summary()
        return render_template(
            "feature_importance.html",
            perm_top5=perm_top5,
            perm_all=perm_all,
            native_all=native_all,
            summary=summary,
        )

    @app.route("/recommendations")
    def recommendations():
        return render_template("recommendations.html")

    @app.route("/history")
    def history():
        records = history_service.get_recent(limit=50)
        history_summary = history_service.get_summary()
        # Reverse for chronological trend chart
        chart_records = list(reversed(records))
        return render_template(
            "history.html",
            records=records,
            chart_records=chart_records,
            history_summary=history_summary,
        )

    @app.route("/history/clear", methods=["POST"])
    def clear_history():
        deleted = history_service.clear_history()
        flash(f"Cleared {deleted} anonymous prediction record(s).", "info")
        return redirect(url_for("history"))

    @app.route("/about")
    def about():
        summary = analytics_service.get_metrics_summary()
        cv_results = analytics_service.get_cv_results()
        model_meta = model_service.get_model_metadata()
        return render_template(
            "about.html",
            summary=summary,
            cv_results=cv_results,
            model_meta=model_meta,
        )

    @app.route("/outputs/<folder>/<path:filename>")
    def serve_output_image(folder: str, filename: str):
        """Serve verified project plot images from an allowlisted output subfolder."""
        base_dir = allowed_output_dirs.get(folder)
        if base_dir is None:
            abort(404)
        # Allow only PNG image files
        if not filename.lower().endswith(".png"):
            abort(404)
        return send_from_directory(base_dir, filename)

    @app.route("/health")
    def health():
        return jsonify(
            {
                "status": "ok" if model_service.is_loaded else "degraded",
                "model_loaded": model_service.is_loaded,
                "expected_features": model_service.expected_features,
            }
        )

    @app.errorhandler(404)
    def not_found_error(_error):
        return render_template("404.html"), 404

    @app.errorhandler(500)
    def internal_error(_error):
        return render_template("500.html"), 500

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() in {"1", "true", "yes"}
    app.run(host="127.0.0.1", port=port, debug=debug_mode)
