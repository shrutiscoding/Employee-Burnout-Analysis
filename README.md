# Employee Burnout Analysis and Prediction

**Internship Program:** TIRTC / VOIS  
**Project Type:** Supervised Machine Learning — Regression  
**Target Variable:** `Burn Rate` (continuous scale from `0.0` to `1.0`)

---

## 🌐 Live Application

**The Employee Burnout Prediction System is deployed and publicly accessible.**

- **Live Application:** https://employee-burnout-prediction-j9uo.onrender.com/
- **Health Check:** https://employee-burnout-prediction-j9uo.onrender.com/health
- **GitHub Repository:** https://github.com/shrutiscoding/Employee-Burnout-Analysis
- **Hosting Platform:** Render
- **Production Server:** Gunicorn

The deployed Flask application loads the existing trained Gradient Boosting model and supports real-time Burn Rate predictions.

### Verified Model Performance

| Metric | Score |
|---|---:|
| MAE | 0.04699 |
| RMSE | 0.05998 |
| R² Score | 0.90554 |

**Deployment Status:** Successfully deployed and prediction tested.

---

## 1. Project Overview

Employee burnout is a growing organizational challenge characterized by physical, emotional, and mental exhaustion from prolonged workplace stress.

This project builds an end-to-end, reproducible, and **leak-free** supervised machine learning regression pipeline to analyze workforce wellness data, predict employee **Burn Rate** (`0.0` to `1.0`), identify the strongest predictive factors, and recommend practical, ethical workplace interventions.

The project also includes a responsive Flask web application that makes the trained model accessible through an interactive web interface.

## 2. Problem Statement

Given employee demographic, role, work-setup, resource allocation, and mental fatigue records, predict each employee's continuous **Burn Rate** (`0` = low/no burnout, `1` = severe burnout) accurately using supervised regression, while clearly distinguishing predictive association from causation.

## 3. Objectives

- Inspect, validate, and clean the raw Excel workforce dataset (`22,750` records, `9` columns).
- Perform thorough Exploratory Data Analysis (EDA) with 11 informative visualizations.
- Build a leak-free Scikit-learn `Pipeline` + `ColumnTransformer` (imputation, scaling, encoding strictly inside training/CV folds).
- Compare a `DummyRegressor` baseline against `LinearRegression`, `Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`, and `XGBRegressor` using **5-fold cross-validation**.
- Tune the best model strictly on the training set using `RandomizedSearchCV`.
- Evaluate the final tuned model honestly on an untouched **20% test set** (`MAE`, `RMSE`, `R²`).
- Interpret key predictors using **Permutation Importance** and native tree feature importances.
- Provide actionable, ethically grounded business recommendations.
- Deploy the trained model through a responsive Flask web application.

## 4. Dataset Description

**Source File:** `dataset/2.Dataset_Workforce Wellness Analytics.xlsx` (sheet: `in`)  
**Raw Dimensions:** `22,750` rows × `9` columns  
**Cleaned Dimensions:** `21,626` rows × `9` columns (after removing `1,124` rows missing the target `Burn Rate`; `0` exact duplicates)

| Column | Type | Missing (Raw) | Range / Values | Role |
|---|---|---|---|---|
| `Employee ID` | Object | 0 (0.00%) | 22,750 unique IDs | Excluded identifier |
| `Date of Joining` | Datetime | 0 (0.00%) | `2008-01-01` – `2008-12-31` | `Join Month` extracted |
| `Gender` | Categorical | 0 (0.00%) | `Female` (11,908), `Male` (10,842) | One-Hot Encoded |
| `Company Type` | Categorical | 0 (0.00%) | `Service` (14,833), `Product` (7,917) | One-Hot Encoded |
| `WFH Setup Available` | Categorical | 0 (0.00%) | `Yes` (12,290), `No` (10,460) | One-Hot Encoded |
| `Designation` | Integer | 0 (0.00%) | `0` (Junior) – `5` (Senior) | Ordinal numeric |
| `Resource Allocation` | Float | 1,381 (6.07%) | `1.0` – `10.0` | Median imputed (train-only) |
| `Mental Fatigue Score` | Float | 2,117 (9.31%) | `0.0` – `10.0` | Median imputed (train-only) |
| `Burn Rate` | Float | 1,124 (4.94%) | `0.00` – `1.00` (mean `0.452`) | **Regression Target (`y`)** |

## 5. Technology Stack

- **Language:** Python 3.11+
- **Data Handling:** Pandas, NumPy, OpenPyXL
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Model Persistence:** Joblib
- **Web Framework:** Flask
- **Web Server:** Gunicorn
- **Database:** SQLite
- **Frontend:** HTML, CSS, Bootstrap, JavaScript, Chart.js, Lucide Icons, Jinja2
- **Notebook & Documentation:** Jupyter Notebook (`nbformat`, `nbclient`, `ipykernel`), `python-pptx`

## 6. Project Directory Structure

```text
TIRTC-Employee-Burnout-Analysis/
│
├── dataset/
│   └── 2.Dataset_Workforce Wellness Analytics.xlsx
│
├── notebooks/
│   └── Employee_Burnout_Analysis.ipynb
│
├── models/
│   └── best_burnout_model.joblib
│
├── outputs/
│   ├── eda/                     # 11 generated EDA plots
│   ├── evaluation/              # CV comparison, test plots, CSV & JSON metrics
│   └── feature_importance/      # Permutation & native importance plots + CSVs
│
├── screenshots/
│   ├── 01_dataset_preview.png
│   ├── 02_missing_value_analysis.png
│   ├── 03_eda_overview.png
│   ├── 04_model_comparison.png
│   ├── 05_final_evaluation.png
│   └── 06_feature_importance.png
│
├── webapp/
│   ├── app.py
│   ├── config.py
│   ├── requirements.txt
│   ├── .env.example
│   ├── services/
│   │   ├── model_service.py
│   │   ├── analytics_service.py
│   │   └── history_service.py
│   ├── templates/
│   ├── static/
│   ├── tests/
│   │   └── test_app.py
│   └── README.md
│
├── 3.DIY_YourName_TIRTC_December2026.pptx
├── Employee_Burnout_Analysis_Final.pptx
├── README.md
├── requirements.txt
└── .gitignore
```

## 7. Installation Instructions

```bash
# 1. Clone the repository
git clone https://github.com/shrutiscoding/Employee-Burnout-Analysis.git

# 2. Navigate to the project directory
cd Employee-Burnout-Analysis

# 3. Create and activate a virtual environment (optional)
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

# 4. Install ML project dependencies
pip install -r requirements.txt
```

## 8. How to Run the Notebook

The notebook automatically locates the Excel dataset inside `dataset/` whether launched from the project root or from `notebooks/`.

```bash
jupyter notebook notebooks/Employee_Burnout_Analysis.ipynb
```

Or run non-interactively using `nbclient` / `jupyter nbconvert`:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Employee_Burnout_Analysis.ipynb
```

It is also **Google Colab-compatible** if you upload the project folder / Excel file into `dataset/`.

## 9. Data Preprocessing Methodology

1. **Target cleaning:** Removed `1,124` rows (`4.94%`) with missing `Burn Rate` — target labels are never imputed.
2. **Duplicate check:** Confirmed `0` exact duplicate rows and `0` duplicate `Employee ID`s.
3. **Range validation:** Verified all numerical features lie strictly within valid domain bounds.
4. **Identifier exclusion:** Dropped `Employee ID` before modeling.
5. **Date handling:** Parsed `Date of Joining` to datetime and extracted `Join Month`.
6. **Leak-free Pipeline (`ColumnTransformer`):**
   - **Numeric features** (`Designation`, `Resource Allocation`, `Mental Fatigue Score`, `Join Month`): `SimpleImputer(strategy="median")` + `StandardScaler()` (for linear/ridge models).
   - **Categorical features** (`Gender`, `Company Type`, `WFH Setup Available`): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(drop="first", handle_unknown="ignore")`.
   - All imputers, encoders, and scalers are fitted **exclusively on training folds** inside cross-validation after an `80:20` train-test split (`random_state=42`).

## 10. Key EDA Findings

- **Target Distribution:** `Burn Rate` is approximately symmetric (`mean = 0.452`, `median = 0.450`, `IQR = 0.31 – 0.59`).
- **Strongest Positive Correlations with `Burn Rate`:**
  - `Mental Fatigue Score`: `r = +0.9445`
  - `Resource Allocation`: `r = +0.8563`
  - `Designation`: `r = +0.7376` (mean rises monotonically from `0.1510` at level `0` to `0.8570` at level `5`)
- **Work-From-Home (`WFH Setup Available`):** Employees **without** a WFH setup average **`0.5178`** vs **`0.3960`** for those with WFH setup (`r = -0.3063`).
- **Gender:** Male mean `0.4843` vs Female mean `0.4228` (`r = +0.1549`).
- **Company Type:** Nearly identical (`Service` `0.4526` vs `Product` `0.4508`, `r = -0.0043`).
- **Date of Joining:** Flat across all 12 months of `2008` with near-zero linear correlation.

## 11. Models Implemented & Cross-Validation Methodology

All models were evaluated using identical **5-fold cross-validation** (`KFold(n_splits=5, shuffle=True, random_state=42)`) on the **17,300 training records**. Primary selection criterion: **lowest 5-fold CV MAE**.

| Model | CV MAE | CV RMSE | CV R² |
|---|---:|---:|---:|
| **Gradient Boosting (Selected)** | **0.04756** | **0.06074** | **0.90673** |
| XGBoost | 0.04776 | 0.06106 | 0.90578 |
| Random Forest | 0.04826 | 0.06221 | 0.90216 |
| Linear Regression | 0.05382 | 0.07146 | 0.87101 |
| Ridge Regression | 0.05382 | 0.07146 | 0.87101 |
| Dummy Regressor (Baseline) | 0.16007 | 0.19897 | -0.00014 |

### Hyperparameter Tuning (`RandomizedSearchCV` on Training Set Only)

- **Best Model:** `GradientBoostingRegressor`
- **Untuned 5-Fold CV MAE:** `0.04756`
- **Tuned 5-Fold CV MAE:** `0.04726` (improvement: `+0.00030`)
- **Best Hyperparameters:** `n_estimators=200`, `learning_rate=0.05`, `max_depth=5`, `subsample=0.9`, `min_samples_split=5`, `min_samples_leaf=5`

## 12. Final Test Set Evaluation

Evaluated once on the **untouched 20% test set (`4,326` records)**:

| Metric | Final Tuned Gradient Boosting | Interpretation |
|---|---:|---|
| **MAE** | **`0.04699`** | Predictions differ from actual Burn Rate by ~`0.047` on average (0–1 scale) |
| **RMSE** | **`0.05998`** | Penalizes larger errors more heavily; far lower than baseline (`~0.199`) |
| **R² Score** | **`0.90554`** | Explains **90.55%** of variance in unseen test data |

The saved model pipeline is available at [`models/best_burnout_model.joblib`](models/best_burnout_model.joblib).

## 13. Feature Importance Findings (Permutation Importance)

Measured on the untouched test set as the mean increase in **MAE** when each feature is randomly shuffled:

| Rank | Feature | Mean Increase in MAE | Std Dev |
|---:|---|---:|---:|
| 1 | `Mental Fatigue Score` | `0.11788` | `0.00200` |
| 2 | `Resource Allocation` | `0.03482` | `0.00084` |
| 3 | `Designation` | `0.01028` | `0.00041` |
| 4 | `WFH Setup Available` | `0.00098` | `0.00011` |
| 5 | `Gender` | `0.00018` | `0.00005` |
| 6 | `Join Month` | `0.00005` | `0.00004` |
| 7 | `Company Type` | `0.00003` | `0.00002` |

> **Note:** Feature importance reflects **predictive association**, *not* direct causation.

## 14. Business Recommendations

1. **Monitor Excessive Workload & Resource Allocation:** Cap sustained high-allocation periods and review team workload distribution regularly.
2. **Expand Mental Health & Employee Assistance Support:** Provide confidential EAP counseling and train managers to recognize fatigue early.
3. **Encourage Regular Breaks & Recovery Schedules:** Promote realistic deadlines, focus blocks, and healthy PTO usage—especially for senior designations (`3–5`).
4. **Improve Remote / Hybrid Work Support:** Evaluate flexible hybrid policies and home-office setup stipends given the observed `0.122` Burn Rate gap between employees without vs. with WFH setups.
5. **Conduct Regular Confidential Well-Being Surveys:** Use anonymous pulse surveys to track aggregate fatigue and workload trends proactively.

## 15. Screenshots

| Dataset Preview | Missing Value Analysis |
|---|---|
| ![Dataset Preview](screenshots/01_dataset_preview.png) | ![Missing Value Analysis](screenshots/02_missing_value_analysis.png) |

| EDA Overview | Cross-Validation Comparison |
|---|---|
| ![EDA Overview](screenshots/03_eda_overview.png) | ![Model Comparison](screenshots/04_model_comparison.png) |

| Final Test Evaluation | Feature Importance |
|---|---|
| ![Final Evaluation](screenshots/05_final_evaluation.png) | ![Feature Importance](screenshots/06_feature_importance.png) |

## 16. Limitations

- All `Date of Joining` values come from a single year (`2008`); longitudinal trends are unavailable.
- Unobserved workplace factors (manager style, team culture, shift lengths, compensation, personal stressors) are not captured.
- `Mental Fatigue Score` is self-reported and may carry subjective noise.
- Predictive importance does not establish causal impact of workplace interventions.

## 17. Future Scope

- Incorporate multi-year longitudinal well-being tracking.
- Add demographic subgroup fairness audits and local SHAP explanations.
- Enrich modeling with anonymized survey feedback and workload/overtime logs.
- Deploy an aggregate, privacy-preserving HR wellness dashboard with drift monitoring.

## 18. Ethical Considerations

- Model predictions must **only be used to support employees**—never to punish, rank, discriminate against, terminate, or automate employment decisions.
- Prioritize aggregate team-level insights over individual surveillance.
- Maintain strict data privacy, confidentiality, and human-in-the-loop oversight.
- Predictions are indicative wellness signals, not medical diagnoses.
- Predictive associations do not establish causation.

## 19. Flask Web Application

The project includes a responsive Flask web application inside the [`webapp/`](webapp/) directory. It serves the existing trained Gradient Boosting pipeline (`models/best_burnout_model.joblib`) without modifying the original internship deliverables.

### Live Deployment

- **Live Application:** https://employee-burnout-prediction-j9uo.onrender.com/
- **Health Check:** https://employee-burnout-prediction-j9uo.onrender.com/health
- **Hosting:** Render
- **Production Server:** Gunicorn

### Key Features

- **Dashboard:** Displays dataset summary, selected model, and verified test metrics (`MAE: 0.04699`, `RMSE: 0.05998`, `R²: 0.90554`).
- **Burn Rate Prediction:** Validated form matching the exact 7-feature pipeline schema (`Designation`, `Resource Allocation`, `Mental Fatigue Score`, `Join Month` from `Date of Joining`, `Gender`, `Company Type`, `WFH Setup Available`).
- **Prediction Results:** Displays predicted Burn Rate, an illustrative category, visual gauge, supportive interpretation, and recommendations.
- **Analytics & Feature Importance:** Interactive Chart.js visualizations alongside original `outputs/eda/` and `outputs/feature_importance/` plots.
- **Anonymous Prediction History:** Minimal privacy-preserving SQLite log (timestamp, predicted Burn Rate, and illustrative category only) with a clear-history button.
- **Well-being Recommendations & About Page:** Supportive, non-punitive HR guidance, methodology, limitations, and ethical considerations.
- **Error Handling & Health Check:** Custom 404/500 pages and a health endpoint for deployment monitoring.

### Run the Flask Application Locally

```bash
# Install web application dependencies
pip install -r webapp/requirements.txt

# Navigate to the web application directory
cd webapp

# Start the Flask application
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

### Run Tests

From the project root:

```bash
pytest webapp/tests/test_app.py -v
```

See [`webapp/README.md`](webapp/README.md) for detailed web application documentation, configuration, installation, and testing instructions.

## 20. Author / Student Information

- **Student Name:** Shruti Chougale
- **Internship Program:** TIRTC / VOIS
- **Project Title:** Employee Burnout Analysis and Prediction
- **GitHub Repository:** https://github.com/shrutiscoding/Employee-Burnout-Analysis
- **Live Project:** https://employee-burnout-prediction-j9uo.onrender.com/

---

**Built as part of the TIRTC / VOIS Internship Project.**
