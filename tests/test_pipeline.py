import os
import pytest
import pandas as pd
import numpy as np

from src.utils import load_config
from src.data_pipeline import DataPipeline
from src.predict import CreditRiskPredictor


def test_config_loading():
    config = load_config()
    assert "data" in config
    assert "preprocessing" in config
    assert "models" in config
    assert config["preprocessing"]["target"] == "TARGET"


def test_feature_engineering():
    pipeline = DataPipeline()
    sample_df = pd.DataFrame({
        "AMT_ANNUITY": [25000, 50000],
        "AMT_CREDIT": [500000, 1000000],
        "AMT_INCOME_TOTAL": [180000, 300000],
        "CNT_FAM_MEMBERS": [2, 4],
        "DAYS_EMPLOYED": [365243, -1000],
        "DAYS_BIRTH": [-14000, -18000]
    })
    res = pipeline.engineer_features(sample_df)

    assert "PAYMENT_RATE" in res.columns
    assert "INCOME_CREDIT_PERC" in res.columns
    assert "INCOME_PER_PERSON" in res.columns
    assert "ANNUITY_INCOME_PERC" in res.columns
    assert np.isnan(res["DAYS_EMPLOYED"].iloc[0])


def test_predictor_input_cleaning():
    # If model exists, verify prediction shape
    config = load_config()
    if os.path.exists(config["models"]["best_model_path"]):
        predictor = CreditRiskPredictor()
        sample = {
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
            "CNT_FAM_MEMBERS": 2,
        }
        output = predictor.predict(sample)
        assert "default_probability" in output
        assert "risk_tier" in output
        assert "recommendation" in output
