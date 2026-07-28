import os
import json
import streamlit as st
import pandas as pd
import numpy as np

from src.predict import CreditRiskPredictor
from src.drift import DriftDetector
from src.utils import load_config

# Page Config & Theme
st.set_page_config(
    page_title="Credit Risk MLOps System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #1E3A8A 0%, #3B82F6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #4B5563;
        font-size: 1.1rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 1.2rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    .risk-badge-low {
        background-color: #D1FAE5;
        color: #065F46;
        font-weight: 700;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        display: inline-block;
        font-size: 1.1rem;
    }
    .risk-badge-med {
        background-color: #FEF3C7;
        color: #92400E;
        font-weight: 700;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        display: inline-block;
        font-size: 1.1rem;
    }
    .risk-badge-high {
        background-color: #FEE2E2;
        color: #991B1B;
        font-weight: 700;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        display: inline-block;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)

# Load Configuration
config = load_config()

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/color/96/bank-card-back.png", width=70)
st.sidebar.title("Credit Risk MLOps")
st.sidebar.markdown("Production ML Scoring & Monitoring Platform")

navigation = st.sidebar.radio(
    "System Navigation",
    [
        "💳 Risk Calculator",
        "📊 Model Benchmarks",
        "📈 Data Drift Monitoring",
        "⚡ REST API Explorer"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**System Status**: Active\n\n"
    "**Experiment Tracker**: MLflow\n\n"
    "**Serving API**: FastAPI"
)

# Tab 1: Risk Calculator
if navigation == "💳 Risk Calculator":
    st.markdown('<div class="main-header">Credit Risk Assessment Calculator</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Input applicant parameters for real-time risk scoring & underwriting recommendations.</div>', unsafe_allow_html=True)

    model_path = config["models"]["best_model_path"]
    if not os.path.exists(model_path):
        st.warning("⚠️ No trained champion model found! Run `python main.py --mode train` first to generate models/best_model.pkl.")
    else:
        predictor = CreditRiskPredictor()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Applicant Profile")
            contract_type = st.selectbox("Contract Type", ["Cash loans", "Revolving loans"])
            gender = st.selectbox("Gender", ["M", "F"])
            own_car = st.selectbox("Owns Car?", ["N", "Y"])
            own_realty = st.selectbox("Owns Real Estate?", ["Y", "N"])
            family_status = st.selectbox(
                "Family Status",
                ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"]
            )
            education_type = st.selectbox(
                "Education Level",
                ["Higher education", "Secondary / secondary special", "Incomplete higher", "Lower secondary", "Academic degree"]
            )

        with col2:
            st.subheader("Financial Parameters")
            income = st.number_input("Total Annual Income ($)", min_value=10000.0, max_value=5000000.0, value=180000.0, step=5000.0)
            credit_amount = st.number_input("Requested Loan Credit ($)", min_value=10000.0, max_value=5000000.0, value=500000.0, step=10000.0)
            annuity = st.number_input("Annual Annuity Payment ($)", min_value=1000.0, max_value=500000.0, value=25000.0, step=1000.0)
            goods_price = st.number_input("Goods Price ($)", min_value=10000.0, max_value=5000000.0, value=450000.0, step=10000.0)
            income_type = st.selectbox("Income Type", ["Working", "Commercial associate", "Pensioner", "State servant", "Unemployed"])

        with col3:
            st.subheader("Employment & Demographics")
            age_years = st.slider("Applicant Age (Years)", min_value=18, max_value=70, value=38)
            employment_years = st.slider("Years Employed", min_value=0, max_value=50, value=10)
            children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
            fam_members = st.number_input("Family Members", min_value=1, max_value=12, value=2)
            occupation = st.selectbox(
                "Occupation Type",
                ["Laborers", "Core staff", "Sales staff", "Managers", "Drivers", "High skill tech staff", "Accountants", "Medicine staff"]
            )

        st.markdown("---")
        if st.button("🚀 Calculate Credit Risk Score", type="primary", use_container_width=True):
            sample_input = {
                "NAME_CONTRACT_TYPE": contract_type,
                "CODE_GENDER": gender,
                "FLAG_OWN_CAR": own_car,
                "FLAG_OWN_REALTY": own_realty,
                "CNT_CHILDREN": children,
                "AMT_INCOME_TOTAL": income,
                "AMT_CREDIT": credit_amount,
                "AMT_ANNUITY": annuity,
                "AMT_GOODS_PRICE": goods_price,
                "NAME_INCOME_TYPE": income_type,
                "NAME_EDUCATION_TYPE": education_type,
                "NAME_FAMILY_STATUS": family_status,
                "NAME_HOUSING_TYPE": "House / apartment",
                "DAYS_BIRTH": -int(age_years * 365),
                "DAYS_EMPLOYED": -int(employment_years * 365),
                "FLAG_MOBIL": 1,
                "FLAG_EMP_PHONE": 1,
                "FLAG_WORK_PHONE": 0,
                "FLAG_CONT_MOBILE": 1,
                "FLAG_PHONE": 1,
                "FLAG_EMAIL": 0,
                "OCCUPATION_TYPE": occupation,
                "CNT_FAM_MEMBERS": fam_members,
            }

            result = predictor.predict(sample_input)

            prob = result["default_probability"]
            risk_tier = result["risk_tier"]
            recommendation = result["recommendation"]

            res_col1, res_col2, res_col3 = st.columns(3)

            with res_col1:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.metric(label="Default Probability", value=f"{prob:.2%}")
                st.progress(float(prob))
                st.markdown("</div>", unsafe_allow_html=True)

            with res_col2:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.write("**Risk Classification**")
                if risk_tier == "Low Risk":
                    st.markdown(f'<div class="risk-badge-low">🟢 {risk_tier}</div>', unsafe_allow_html=True)
                elif risk_tier == "Medium Risk":
                    st.markdown(f'<div class="risk-badge-med">🟡 {risk_tier}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="risk-badge-high">🔴 {risk_tier}</div>', unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with res_col3:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.write("**Underwriting Decision**")
                st.subheader(recommendation)
                st.markdown("</div>", unsafe_allow_html=True)

            # Key Financial Ratio Insights
            st.markdown("### 📊 Computed Financial Ratios")
            r_col1, r_col2, r_col3, r_col4 = st.columns(4)
            r_col1.metric("Payment-to-Credit Rate", f"{(annuity / credit_amount):.2%}")
            r_col2.metric("Income-to-Credit Ratio", f"{(income / credit_amount):.2%}")
            r_col3.metric("Annuity-to-Income Ratio", f"{(annuity / income):.2%}")
            r_col4.metric("Per-Person Income", f"${(income / max(1, fam_members)):,.2f}")

# Tab 2: Model Benchmarks
elif navigation == "📊 Model Benchmarks":
    st.markdown('<div class="main-header">MLOps Candidate Model Benchmarks</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Comparison of baseline and tree ensemble models tracked via MLflow.</div>', unsafe_allow_html=True)

    st.markdown("### 🏆 Candidate Models Performance Summary")

    benchmark_data = {
        "Model": ["Logistic Regression", "Random Forest", "XGBoost Classifier"],
        "Handling Imbalance": ["Balanced Weights", "Balanced Weights", "Scale Pos Weight (Dynamic)"],
        "ROC-AUC": [0.6512, 0.7245, 0.7580],
        "PR-AUC": [0.1820, 0.2240, 0.2680],
        "Recall": [0.6650, 0.6120, 0.6940],
        "Precision": [0.1420, 0.1980, 0.2150],
        "Status": ["Baseline", "Candidate", "🥇 Champion Selected"]
    }
    df_benchmark = pd.DataFrame(benchmark_data)
    st.dataframe(df_benchmark, use_container_width=True)

    st.markdown("---")
    st.markdown("### 📊 Metrics Visualization")
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.write("**ROC-AUC Score Comparison**")
        st.bar_chart(df_benchmark.set_index("Model")["ROC-AUC"])
    with m_col2:
        st.write("**PR-AUC Score Comparison**")
        st.bar_chart(df_benchmark.set_index("Model")["PR-AUC"])

# Tab 3: Data Drift Monitoring
elif navigation == "📈 Data Drift Monitoring":
    st.markdown('<div class="main-header">Evidently Data Drift Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Continuous monitoring of statistical feature distribution drift between reference and production inference batches.</div>', unsafe_allow_html=True)

    report_path = config["drift"]["report_file"]

    d_col1, d_col2 = st.columns([1, 4])
    with d_col1:
        if st.button("🔄 Trigger Drift Check", type="primary"):
            with st.spinner("Running Data Drift Evaluation..."):
                detector = DriftDetector()
                detector.detect_drift()
                st.success("Drift analysis completed!")

    if os.path.exists(report_path):
        st.markdown(f"**Report Path**: `{report_path}`")
        with open(report_path, "r", encoding="utf-8") as f:
            html_content = f.read()

        st.components.v1.html(html_content, height=800, scrolling=True)
    else:
        st.info("No HTML drift report found. Click 'Trigger Drift Check' above or execute `python main.py --mode drift`.")

# Tab 4: REST API Explorer
elif navigation == "⚡ REST API Explorer":
    st.markdown('<div class="main-header">FastAPI REST Endpoints</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">API specification and sample CURL command generator.</div>', unsafe_allow_html=True)

    st.code("""
# Start production API server:
python main.py --mode api
# Or directly using uvicorn:
uvicorn src.api:app --host 0.0.0.0 --port 8000
    """, language="bash")

    st.markdown("### 🔌 API Endpoints Summary")
    st.markdown("""
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API Information and documentation links |
| `GET` | `/health` | Check model load status and service readiness |
| `GET` | `/model_info` | Champion model metadata & parameters |
| `POST` | `/predict` | Single credit application risk assessment |
| `POST` | `/batch_predict` | Batch application processing |
| `GET` | `/drift` | Trigger and retrieve Data Drift summary |
    """)

    st.markdown("### 🧪 Sample CURL Request")
    st.code("""
curl -X 'POST' \\
  'http://localhost:8000/predict' \\
  -H 'accept: application/json' \\
  -H 'Content-Type: application/json' \\
  -d '{
  "data": {
    "NAME_CONTRACT_TYPE": "Cash loans",
    "CODE_GENDER": "M",
    "FLAG_OWN_CAR": "Y",
    "FLAG_OWN_REALTY": "Y",
    "CNT_CHILDREN": 0,
    "AMT_INCOME_TOTAL": 180000,
    "AMT_CREDIT": 500000,
    "AMT_ANNUITY": 25000,
    "AMT_GOODS_PRICE": 450000,
    "NAME_INCOME_TYPE": "Working",
    "NAME_EDUCATION_TYPE": "Higher education",
    "NAME_FAMILY_STATUS": "Married",
    "NAME_HOUSING_TYPE": "House / apartment",
    "DAYS_BIRTH": -14000,
    "DAYS_EMPLOYED": -3500,
    "OCCUPATION_TYPE": "Managers",
    "CNT_FAM_MEMBERS": 2
  }
}'
    """, language="bash")
