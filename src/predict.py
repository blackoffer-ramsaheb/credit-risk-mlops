import os
import joblib
import numpy as np
import pandas as pd

try:
    from src.utils import load_config, setup_logger
except ImportError:
    from utils import load_config, setup_logger

logger = setup_logger("Predictor")


class CreditRiskPredictor:
    """
    Inference Engine for Credit Risk Assessment and Scorecard Tiering.
    """

    def __init__(self, config_path="config.yaml"):
        self.config = load_config(config_path)
        self.model_path = self.config["models"]["best_model_path"]
        self.preprocessor_path = self.config["models"]["preprocessor_path"]
        self.id_col = self.config["preprocessing"]["id_col"]
        self.target = self.config["preprocessing"]["target"]

        if not os.path.exists(self.model_path) or not os.path.exists(self.preprocessor_path):
            raise FileNotFoundError(
                f"Model or Preprocessor not found! Check {self.model_path} and {self.preprocessor_path}."
            )

        logger.info(f"Loading champion model from {self.model_path}...")
        self.model = joblib.load(self.model_path)
        logger.info(f"Loading fitted preprocessor from {self.preprocessor_path}...")
        self.preprocessor = joblib.load(self.preprocessor_path)

    def _engineer_features(self, df):
        """Ensures feature parity with training pipeline."""
        df = df.copy()

        if "DAYS_EMPLOYED" in df.columns:
            df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)

        if "AMT_ANNUITY" in df.columns and "AMT_CREDIT" in df.columns:
            df["PAYMENT_RATE"] = df["AMT_ANNUITY"] / (df["AMT_CREDIT"] + 1e-6)

        if "AMT_INCOME_TOTAL" in df.columns and "AMT_CREDIT" in df.columns:
            df["INCOME_CREDIT_PERC"] = df["AMT_INCOME_TOTAL"] / (df["AMT_CREDIT"] + 1e-6)

        if "AMT_INCOME_TOTAL" in df.columns and "CNT_FAM_MEMBERS" in df.columns:
            df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / (df["CNT_FAM_MEMBERS"].replace(0, 1) + 1e-6)

        if "AMT_ANNUITY" in df.columns and "AMT_INCOME_TOTAL" in df.columns:
            df["ANNUITY_INCOME_PERC"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1e-6)

        if "DAYS_BIRTH" in df.columns and "DAYS_EMPLOYED" in df.columns:
            df["EMPLOYMENT_AGE_PERC"] = df["DAYS_EMPLOYED"] / (df["DAYS_BIRTH"] + 1e-6)

        return df

    def _clean_input(self, data):
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, pd.Series):
            df = data.to_frame().T
        elif isinstance(data, pd.DataFrame):
            df = data.copy()
        else:
            raise ValueError("Input data must be a dictionary, pandas Series, or DataFrame.")

        df = self._engineer_features(df)

        drop_cols = [c for c in [self.id_col, self.target] if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)

        # Pad missing feature columns expected by ColumnTransformer
        if hasattr(self.preprocessor, "feature_names_in_"):
            expected_cols = list(self.preprocessor.feature_names_in_)
            for col in expected_cols:
                if col not in df.columns:
                    df[col] = np.nan
            df = df[expected_cols]

        return df

    def predict(self, data):
        df = self._clean_input(data)
        processed = self.preprocessor.transform(df)

        prediction = self.model.predict(processed)[0]
        probability = float(self.model.predict_proba(processed)[0][1])

        if probability >= 0.50:
            risk_tier = "High Risk"
            recommendation = "Decline Loan Application"
        elif probability >= 0.25:
            risk_tier = "Medium Risk"
            recommendation = "Manual Underwriting Review Required"
        else:
            risk_tier = "Low Risk"
            recommendation = "Approve Loan Application"

        return {
            "prediction": int(prediction),
            "default_probability": round(probability, 4),
            "risk_tier": risk_tier,
            "recommendation": recommendation,
        }

    def batch_predict(self, dataframe):
        clean_df = self._clean_input(dataframe)
        processed = self.preprocessor.transform(clean_df)

        predictions = self.model.predict(processed)
        probabilities = self.model.predict_proba(processed)[:, 1]

        result = dataframe.copy()
        result["Prediction"] = predictions
        result["Default_Probability"] = np.round(probabilities, 4)

        result["Risk_Tier"] = result["Default_Probability"].apply(
            lambda p: "High Risk" if p >= 0.50 else ("Medium Risk" if p >= 0.25 else "Low Risk")
        )
        return result


if __name__ == "__main__":
    predictor = CreditRiskPredictor()
    sample = {
        "NAME_CONTRACT_TYPE": "Cash loans",
        "CODE_GENDER": "M",
        "FLAG_OWN_CAR": "Y",
        "FLAG_OWN_REALTY": "Y",
        "CNT_CHILDREN": 0,
        "AMT_INCOME_TOTAL": 180000.0,
        "AMT_CREDIT": 500000.0,
        "AMT_ANNUITY": 25000.0,
        "AMT_GOODS_PRICE": 450000.0,
        "NAME_INCOME_TYPE": "Working",
        "NAME_EDUCATION_TYPE": "Higher education",
        "NAME_FAMILY_STATUS": "Married",
        "NAME_HOUSING_TYPE": "House / apartment",
        "DAYS_BIRTH": -14000,
        "DAYS_EMPLOYED": -3500,
        "FLAG_MOBIL": 1,
        "FLAG_EMP_PHONE": 1,
        "FLAG_WORK_PHONE": 0,
        "FLAG_CONT_MOBILE": 1,
        "FLAG_PHONE": 1,
        "FLAG_EMAIL": 0,
        "OCCUPATION_TYPE": "Managers",
        "CNT_FAM_MEMBERS": 2,
    }
    result = predictor.predict(sample)
    print("Inference Result:")
    print(result)