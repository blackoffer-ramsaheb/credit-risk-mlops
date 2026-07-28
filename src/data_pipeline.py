import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from src.utils import load_config, setup_logger
except ImportError:
    from utils import load_config, setup_logger

logger = setup_logger("DataPipeline")


class DataPipeline:
    """
    Production-ready Credit Risk Data Pipeline with Domain Feature Engineering,
    Preprocessing, and Artifact Persistence.
    """

    def __init__(self, config_path="config.yaml"):
        self.config = load_config(config_path)

        self.train_path = self.config["data"]["raw_train_path"]
        self.test_path = self.config["data"]["raw_test_path"]
        self.processed_dir = self.config["data"]["processed_dir"]
        self.reference_path = self.config["data"]["reference_path"]
        self.current_path = self.config["data"]["current_path"]

        self.target = self.config["preprocessing"]["target"]
        self.id_col = self.config["preprocessing"]["id_col"]
        self.missing_threshold = self.config["preprocessing"]["missing_threshold"]
        self.test_size = self.config["preprocessing"]["test_size"]
        self.random_state = self.config["preprocessing"]["random_state"]
        self.preprocessor_path = self.config["models"]["preprocessor_path"]

    def load_data(self):
        logger.info(f"Loading raw datasets from {self.train_path} and {self.test_path}...")
        train_df = pd.read_csv(self.train_path)
        test_df = pd.read_csv(self.test_path)

        logger.info(f"Train Raw Shape: {train_df.shape}")
        logger.info(f"Test Raw Shape : {test_df.shape}")
        return train_df, test_df

    def engineer_features(self, df):
        """Creates financial domain features and cleans known dataset anomalies."""
        df = df.copy()

        # Handle DAYS_EMPLOYED anomaly (365243 represents NaN/unemployed in Home Credit)
        if "DAYS_EMPLOYED" in df.columns:
            df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)

        # Financial ratios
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

    def remove_high_missing(self, train_df, test_df):
        logger.info(f"Filtering out columns with missing ratio > {self.missing_threshold}...")
        missing_percent = train_df.isnull().mean()
        cols_to_drop = missing_percent[missing_percent > self.missing_threshold].index.tolist()

        # Do not drop target or ID column if present
        cols_to_drop = [c for c in cols_to_drop if c not in [self.target, self.id_col]]

        train_df = train_df.drop(columns=cols_to_drop)
        test_df = test_df.drop(columns=cols_to_drop, errors="ignore")

        logger.info(f"Dropped {len(cols_to_drop)} high-missing columns.")
        return train_df, test_df

    def build_preprocessor(self, X):
        categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
        numerical_features = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

        logger.info(f"Numerical Features count: {len(numerical_features)}")
        logger.info(f"Categorical Features count: {len(categorical_features)}")

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, numerical_features),
                ("cat", categorical_pipeline, categorical_features),
            ]
        )

        return preprocessor, numerical_features, categorical_features

    def preprocess(self):
        train_df, test_df = self.load_data()

        # Step 1: Feature Engineering
        logger.info("Executing domain feature engineering...")
        train_df = self.engineer_features(train_df)
        test_df = self.engineer_features(test_df)

        # Step 2: Remove High Missing
        train_df, test_df = self.remove_high_missing(train_df, test_df)

        # Separate target & ID
        y = train_df[self.target]
        drop_cols = [self.target]
        if self.id_col in train_df.columns:
            drop_cols.append(self.id_col)

        X = train_df.drop(columns=drop_cols)

        # Step 3: Save Reference & Current datasets for Data Drift Analysis
        os.makedirs(self.processed_dir, exist_ok=True)
        reference_sample = train_df.sample(n=min(10000, len(train_df)), random_state=self.random_state)
        current_sample = test_df.sample(n=min(5000, len(test_df)), random_state=self.random_state)

        reference_sample.to_csv(self.reference_path, index=False)
        current_sample.to_csv(self.current_path, index=False)
        logger.info(f"Saved drift reference dataset: {self.reference_path}")
        logger.info(f"Saved drift current dataset: {self.current_path}")

        # Step 4: Train/Valid Split
        X_train, X_valid, y_train, y_valid = train_test_split(
            X,
            y,
            test_size=self.test_size,
            stratify=y,
            random_state=self.random_state,
        )

        # Step 5: Build and fit Preprocessor
        preprocessor, num_cols, cat_cols = self.build_preprocessor(X_train)
        logger.info("Fitting ColumnTransformer preprocessor...")

        X_train_proc = preprocessor.fit_transform(X_train)
        X_valid_proc = preprocessor.transform(X_valid)

        test_drop_cols = [c for c in [self.id_col, self.target] if c in test_df.columns]
        X_test_raw = test_df.drop(columns=test_drop_cols, errors="ignore")
        X_test_proc = preprocessor.transform(X_test_raw)

        # Step 6: Save Preprocessor object
        os.makedirs(os.path.dirname(self.preprocessor_path), exist_ok=True)
        joblib.dump(preprocessor, self.preprocessor_path)
        logger.info(f"Preprocessor saved successfully at {self.preprocessor_path}.")

        return (
            X_train_proc,
            X_valid_proc,
            X_test_proc,
            y_train,
            y_valid,
            preprocessor,
        )


if __name__ == "__main__":
    pipeline = DataPipeline()
    X_tr, X_va, X_te, y_tr, y_va, prep = pipeline.preprocess()
    print("\nData Pipeline Execution Completed.")
    print("Train Processed Shape:", X_tr.shape)
    print("Valid Processed Shape:", X_va.shape)
    print("Test Processed Shape :", X_te.shape)