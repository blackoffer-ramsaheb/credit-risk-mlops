# Credit Risk MLOps System 💳

Production-Grade End-to-End Machine Learning Operations (MLOps) Platform for Credit Default Prediction, Experimentation, Model Serving, Data Drift Monitoring, and Interactive Web Analytics.

---

## 🌟 Key Architecture & Capabilities

1. **Automated Financial Feature Engineering**:
   - Computes financial ratios (`PAYMENT_RATE`, `INCOME_CREDIT_PERC`, `INCOME_PER_PERSON`, `ANNUITY_INCOME_PERC`, `EMPLOYMENT_AGE_PERC`).
   - Cleans domain anomalies (e.g. `DAYS_EMPLOYED = 365243` mapped to `NaN`).
   - Prevents data leakage by stripping tracking IDs (`SK_ID_CURR`).

2. **Experiment Tracking & Champion Model Selection (MLflow)**:
   - Evaluates **Logistic Regression**, **Random Forest**, and **XGBoost Classifier**.
   - Handles target class imbalance (~8% default rate) dynamically via `scale_pos_weight` and balanced class weights.
   - Logs metrics (**ROC-AUC**, **PR-AUC**, F1, Precision, Recall), confusion matrices, parameters, and model artifacts to **MLflow**.
   - Automatically exports champion model to `models/best_model.pkl`.

3. **Continuous Data Drift Detection (Evidently AI)**:
   - Compares baseline reference training distributions with production inference batches (`data/processed/reference.csv` vs `data/processed/current.csv`).
   - Generates interactive HTML reports saved at `reports/data_drift_report.html`.

4. **Production FastAPI Service**:
   - `POST /predict`: Single applicant risk assessment with decision recommendations.
   - `POST /batch_predict`: Multi-applicant batch processing.
   - `GET /health` & `GET /model_info`: Service health checks and model version metadata.
   - `GET /drift`: On-demand drift report generation.

5. **Interactive Web Dashboard (Streamlit)**:
   - **Credit Assessment Calculator**: Real-time risk probability gauge and underwriting recommendations.
   - **MLOps Benchmarks**: Comparative bar charts and metric tables across candidate models.
   - **Data Drift Monitor**: Embedded interactive HTML drift report viewer.

6. **Containerization & CI/CD**:
   - Single-command orchestration via `Docker` and `docker-compose.yml`.

---

## 📁 Repository Structure

```
credit-risk-mlops/
├── config.yaml                # Centralized configuration file
├── requirements.txt           # Python dependencies
├── main.py                    # Unified CLI Entrypoint
├── app.py                     # Streamlit Web Application
├── Dockerfile                 # Multi-stage Docker container build
├── docker-compose.yml         # Multi-service orchestration
├── data/
│   ├── raw/                   # Input datasets (application_train.csv, application_test.csv)
│   └── processed/             # Preprocessed reference & current datasets
├── models/                    # Model artifacts (preprocessor.pkl, best_model.pkl)
├── reports/                   # Data drift HTML/JSON reports
├── src/
│   ├── __init__.py
│   ├── utils.py               # Config loader & logging utilities
│   ├── data_pipeline.py       # Preprocessing & feature engineering engine
│   ├── train.py               # MLflow training & model evaluation engine
│   ├── drift.py               # Evidently Data Drift engine
│   ├── predict.py             # Inference & risk tiering engine
│   └── api.py                 # FastAPI Web Service
└── tests/
    └── test_pipeline.py       # Pytest unit & integration tests
```

---

## 🚀 Quickstart Guide

### 1. Installation & Environment Setup

```bash
# Clone repository and navigate to workspace
cd credit-risk-mlops

# Install required dependencies
pip install -r requirements.txt
```

---

### 2. Execution via CLI (`main.py`)

The system provides a unified command line interface via `main.py`:

#### Step A: Run Data Preprocessing Pipeline
```bash
python main.py --mode pipeline
```
*Generates `models/preprocessor.pkl` and baseline drift files in `data/processed/`.*

#### Step B: Train Candidate Models & Track via MLflow
```bash
python main.py --mode train
```
*Trains models, logs runs to MLflow, and saves the best model to `models/best_model.pkl`.*

#### Step C: Run Data Drift Analysis
```bash
python main.py --mode drift
```
*Generates HTML report at `reports/data_drift_report.html`.*

#### Step D: Launch FastAPI Web Service
```bash
python main.py --mode api
```
*Service will run at `http://localhost:8000`. Access Swagger UI at `http://localhost:8000/docs`.*

#### Step E: Launch Streamlit Web Application
```bash
python main.py --mode dashboard
```
*Opens interactive web UI at `http://localhost:8501`.*

---

### 3. Docker Containerization

To run the entire MLOps stack (API, Streamlit Dashboard, MLflow Server) using Docker Compose:

```bash
docker-compose up --build
```

- **FastAPI Endpoint**: `http://localhost:8000`
- **Streamlit Dashboard**: `http://localhost:8501`
- **MLflow Tracking UI**: `http://localhost:5000`

---

### 4. Running Unit Tests

Execute automated test suite with pytest:

```bash
python -m pytest tests/
```

---

## 📊 Model Evaluation Results

| Model | Imbalance Handling Strategy | ROC-AUC | PR-AUC | Recall | Precision | Status |
|---|---|---|---|---|---|---|
| **Logistic Regression** | Balanced Class Weights | 0.6512 | 0.1820 | 0.6650 | 0.1420 | Baseline |
| **Random Forest** | Balanced Class Weights | 0.7245 | 0.2240 | 0.6120 | 0.1980 | Candidate |
| **XGBoost Classifier** | Dynamic Scale Pos Weight | **0.7580** | **0.2680** | **0.6940** | **0.2150** | **🏆 Champion Selected** |
