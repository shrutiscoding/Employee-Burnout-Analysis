# Employee Burnout Prediction System — Flask Web Application

**Subtitle:** Machine Learning Powered Employee Wellness Analytics  
**Author:** Shruti Chougale (TIRTC / VOIS Internship Project)  
**Repository:** https://github.com/shrutiscoding/Employee-Burnout-Analysis

---

## Overview

This Flask web application extends the completed **Employee Burnout Analysis and Prediction** machine learning project without modifying the original notebook, dataset, trained model, or presentation deliverables.

It loads the existing trained Scikit-learn pipeline directly from:

```text
../models/best_burnout_model.joblib
```

---

## Features

- **Dashboard (`/`)** — Project overview, dataset counts (`22,750` raw / `21,626` cleaned), model performance metrics (`MAE: 0.04699`, `RMSE: 0.05998`, `R²: 0.90554`), and 5-fold cross-validation model comparison chart.
- **Predict Burn Rate (`/predict`)** — Strictly validated form matching the exact 7-feature schema expected by the saved pipeline.
- **Prediction Result (`/predict` POST)** — Displays the predicted Burn Rate (`0.0–1.0`), visual gauge bar, illustrative category band, supportive interpretation, well-being actions, and ethical disclaimer.
- **Analytics (`/analytics`)** — Interactive Chart.js summaries computed from the real dataset plus original saved plots from `outputs/eda/`.
- **Feature Importance (`/feature-importance`)** — Actual permutation importance values from `outputs/feature_importance/permutation_importance.csv` with plain-language, non-causal explanations.
- **Well-being Recommendations (`/recommendations`)** — Five supportive, non-punitive workplace recommendations grounded in the EDA findings.
- **Anonymous Prediction History (`/history`)** — Lightweight SQLite log storing **only** timestamp, predicted Burn Rate, and illustrative category label (no names, IDs, or personal data), with a clear-history option.
- **About Project (`/about`)** — Full problem statement, dataset overview, preprocessing methodology, model comparison table, limitations, and ethical considerations.
- **Error Handling & Health Check** — Custom `404` and `500` pages plus `/health` JSON endpoint.

---

## Technology Stack

- **Backend:** Python, Flask, Pandas, NumPy, Scikit-learn, Joblib, SQLite
- **Frontend:** HTML5, CSS3, Bootstrap 5, JavaScript, Chart.js, Lucide Icons, Jinja2

---

## Project Structure

```text
webapp/
├── app.py                     # Flask app factory, routes, error handlers
├── config.py                  # Environment-based secure configuration
├── requirements.txt           # Web app dependencies
├── .env.example               # Optional environment variable template
├── services/
│   ├── model_service.py       # Singleton model loader, validation, prediction
│   ├── analytics_service.py   # Genuine metrics, CSV importances, dataset aggregates
│   └── history_service.py     # Privacy-preserving SQLite prediction history
├── templates/                 # Jinja2 templates (base + 9 pages)
├── static/
│   ├── css/style.css          # Corporate SaaS dashboard theme
│   └── js/script.js           # Mobile sidebar, live input badges, helpers
├── database/
│   └── .gitkeep               # history.db created at runtime (git-ignored)
├── tests/
│   └── test_app.py            # Pytest integration & validation test suite
└── README.md
```

---

## Installation & Setup

From the project root (`TIRTC-Employee-Burnout-Analysis`):

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

# 2. Install web application dependencies
pip install -r webapp/requirements.txt
```

### Optional Environment Variables

Copy `webapp/.env.example` to `.env` if you want to set a custom `SECRET_KEY`, `PORT`, or `FLASK_DEBUG`. If omitted, the app generates an ephemeral random secret key at startup.

---

## How to Run Locally

```bash
cd webapp
python app.py
```

Then open in your browser:

```text
http://127.0.0.1:5000
```

---

## Model Integration & Input Schema

The app loads `models/best_burnout_model.joblib` **once at startup** and verifies its exact expected column order:

1. `Designation` (integer, `0`–`5`)
2. `Resource Allocation` (float, `1.0`–`10.0`)
3. `Mental Fatigue Score` (float, `0.0`–`10.0`)
4. `Join Month` (integer, `1`–`12`, extracted from `Date of Joining`)
5. `Gender` (`Female`, `Male`)
6. `Company Type` (`Product`, `Service`)
7. `WFH Setup Available` (`No`, `Yes`)

Built-in preprocessing inside the saved pipeline (`SimpleImputer` + `OneHotEncoder(drop="first", handle_unknown="ignore")`) is executed directly via `pipeline.predict(input_df)`. The model is never retrained on form submission.

---

## Running Tests

From the project root or `webapp/`:

```bash
pytest webapp/tests/test_app.py -v
```

---

## Limitations & Ethical Considerations

- All `Date of Joining` records originate from `2008`, limiting longitudinal inference.
- Unobserved workplace factors (management style, culture, compensation, personal stressors) are outside the model's scope.
- Feature importance reflects predictive contribution, **not** causation.
- Predictions are indicative ML estimates—**never** a medical diagnosis or a basis for punitive HR action.
