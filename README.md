# ML Risk Scoring & Serving Template

A modular, production-grade machine learning inference template built with **scikit-learn**, **XGBoost**, **FastAPI**, **Streamlit**, and **Docker Compose**.

Implemented end-to-end using a **Heart Disease Risk Detection** pipeline as its reference domain, this repository is designed as a reusable engineering boilerplate for deploying tabular binary classification models—specifically structured to translate directly into **Credit Risk (Probability of Default / LGD)** underwriting and portfolio scoring systems.

---

## Architecture Overview

The system separates model training, real-time/batch API inference, and user interface presentation into decoupled services with strict data contracts:

```text
┌───────────────────────────┐       HTTP / JSON        ┌─────────────────────────────────────────┐
│     Streamlit UI (ui/)    │ ───────────────────────► │         FastAPI Service (app/)          │
│     Port: 8501            │                          │         Port: 8000                      │
│                           │ ◄─────────────────────── │                                         │
│ • Interactive Scoring     │   Probability, Tier,     │ • Pydantic Schema Validation            │
│ • Live Health Monitoring  │   Decision & Version     │ • Lifespan In-Memory Artifact Loading   │
└───────────────────────────┘                          │ • /predict & /predict/batch Endpoints   │
                                                       └────────────────────┬────────────────────┘
                                                                            │ Loads Once at Boot
                                                                            ▼
                                                       ┌─────────────────────────────────────────┐
                                                       │       Serialized Artifacts (artifacts/) │
                                                       │                                         │
                                                       │ • model.joblib / model.pkl              │
                                                       │   └─ HeartFeatureEngineer (src/)        │
                                                       │   └─ ColumnTransformer                  │
                                                       │   └─ Regularized XGBClassifier          │
                                                       │ • metadata.json (SHA-256, CV, Holdout)  │
                                                       └─────────────────────────────────────────┘
```

### Key Engineering Principles
* **Zero Training-Serving Skew:** Custom domain feature engineering (`HeartFeatureEngineer`) and model-specific preprocessing (`ColumnTransformer`) are bundled inside a single `sklearn.pipeline.Pipeline` artifact.
* **Strict Boundary Validation:** FastAPI + Pydantic enforce numeric bounds, required fields, and allowed categorical literals before inputs ever reach `predict_proba()`.
* **Governance & Audit Lineage:** Training runs generate a companion `metadata.json` recording dataset SHA-256 fingerprints, stratified CV stability metrics, holdout validation metrics, and exact library versions.
* **Decoupled Containers:** The Streamlit frontend communicates strictly over REST (`API_URL`) and requires zero ML dependencies (`scikit-learn`, `xgboost`) in its container image.

---

## Repository Structure

```text
ml-risk-serving-template/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application (/health, /predict, /predict/batch)
│   └── schemas.py           # Pydantic input/output validation contracts
├── artifacts/
│   ├── .gitkeep
│   └── metadata.json        # Model lineage, validation metrics, and environment pins
├── src/
│   ├── __init__.py
│   ├── features.py          # Custom scikit-learn transformers & preprocessing builders
│   └── train.py             # Stratified CV check, holdout evaluation, and serialization
├── ui/
│   └── streamlit_app.py     # Interactive scoring sandbox client
├── tests/
│   └── __init__.py
├── .dockerignore
├── .gitignore
├── docker-compose.yml       # Multi-container orchestration with API healthcheck gating
├── Dockerfile.api           # Python 3.11 slim + libgomp1 inference image
├── Dockerfile.ui            # Lightweight frontend image
└── pyproject.toml           # Editable package configuration & split dependency extras
```

---

## Reference Implementation: Heart Disease Risk Detection

The template demonstrates full pipeline lifecycle management on clinical tabular data (`HeartDisease` binary target):
* **Domain Feature Engineering (`src/features.py`):**
  * Preserves informative missingness (`Cholesterol_missing`) prior to converting physiologically invalid zero readings (`Cholesterol`, `RestingBP`) to `NaN` for fold-safe median imputation.
  * Computes age-adjusted chronotropic reserve features (`MaxHR_pct_pred`, `MaxHR_deficit`) and ST depression zero-inflation indicators (`Oldpeak_pos`).
  * Supports model-specific inductive biases: ordinal encoding (`Up < Flat < Down`) for tree ensembles (`build_tree_preprocessor`) vs. Yeo-Johnson power transformation, scaling, and explicit compound risk interactions (`HighRiskSlope_x_ASY`) for regularized linear baselines (`build_linear_preprocessor`).
* **Model & Validation (`src/train.py`):**
  * Evaluates a regularized `XGBClassifier` using 5-fold stratified cross-validation (`ROC-AUC`, `PR-AUC`, `Log-Loss`, `Recall`, `F1`, `Accuracy`) and an untouched 20% holdout split before fitting the final production artifact.

---

## Quickstart

### Option 1: Run with Docker Compose (Recommended)
Ensure `artifacts/model.joblib` has been generated (see Option 2, Step 2 if running for the first time), then build and launch both containers:

```bash
docker compose up --build
```

* **Streamlit Scoring Sandbox:** `http://localhost:8501`
* **FastAPI Interactive Docs (Swagger UI):** `http://localhost:8000/docs`
* **Health Check Endpoint:** `http://localhost:8000/health`

Stop and clean up containers:
```bash
docker compose down
```

### Option 2: Run Locally in a Virtual Environment

1. **Create a Python 3.11+ virtual environment and install in editable mode:**
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[api,ui,dev]"
   ```

2. **Train and serialize the pipeline:**
   Place `heart.csv` inside `data/heart.csv` and run:
   ```bash
   python -m src.train
   ```
   This generates `artifacts/model.joblib`, `artifacts/model.pkl`, and `artifacts/metadata.json`.

3. **Start the FastAPI inference server (Terminal 1):**
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```

4. **Launch the Streamlit frontend (Terminal 2):**
   ```bash
   source .venv/bin/activate
   streamlit run ui/streamlit_app.py --server.port 8501
   ```

---

## API Usage Examples

### Health Check
```bash
curl http://localhost:8000/health
```

### Single-Record Real-Time Scoring (`POST /predict`)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 58,
    "Sex": "M",
    "ChestPainType": "ASY",
    "RestingBP": 140,
    "Cholesterol": 0,
    "FastingBS": 1,
    "RestingECG": "Normal",
    "MaxHR": 118,
    "ExerciseAngina": "Y",
    "Oldpeak": 1.8,
    "ST_Slope": "Flat"
  }'
```

**Sample Response:**
```json
{
  "probability": 0.8914,
  "prediction": 1,
  "risk_tier": "High",
  "model_version": "0.1.0"
}
```

### Batch Portfolio Scoring (`POST /predict/batch`)
Accepts a JSON array of records (`list[PatientFeatures]`) and executes a single vectorized `predict_proba()` pass across all rows.

---

## Adapting This Template for Credit Risk (PD / LGD) Pipelines

To repurpose this boilerplate for a credit underwriting or portfolio risk model:

1. **Feature Engineering (`src/features.py`):**
   * Replace `HeartFeatureEngineer` with domain-specific credit transformations (e.g., debt-to-income ratios, revolving utilization velocity, delinquency flag indicators, or Weight-of-Evidence / monotonic binning transformers).
   * Keep stateful statistics (medians, outlier winsorization caps, WoE bin edges) strictly inside `.fit()` to prevent data leakage across out-of-time or stratified validation splits.
2. **Governance & Validation (`src/train.py`):**
   * Swap stratified random splits for **Out-of-Time (OOT)** cohort splits to validate temporal stability across macroeconomic cycles.
   * Extend `metadata.json` with credit-specific validation metrics (KS statistic, Gini coefficient, Population Stability Index baselines, and calibrated PD cutoffs).
3. **API Contracts (`app/schemas.py` & `app/main.py`):**
   * Replace `PatientFeatures` with borrower/application attributes (`annual_income`, `fico_score`, `loan_amnt`, `inq_last_6mths`, `loan_purpose`).
   * Map output `risk_tier` buckets to underwriting policy actions (`Auto-Approve`, `Manual Underwriting Review`, `Decline`) and extend `PredictionResponse` with top SHAP feature attributions to support regulatory **Adverse Action Notice** reason codes.
4. **Frontend Sandbox (`ui/streamlit_app.py`):**
   * Update form widgets to match the new borrower schema and optionally add a CSV uploader tab wired to `POST /predict/batch` for portfolio stress-testing.
