import os
import joblib
import numpy as np
import mlflow
import mlflow.sklearn
import xgboost as xgb

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

try:
    from src.data_pipeline import DataPipeline
    from src.utils import load_config, setup_logger
except ImportError:
    from data_pipeline import DataPipeline
    from utils import load_config, setup_logger

logger = setup_logger("ModelTrainer")


class ModelTrainer:
    """
    Model Training engine with MLflow Experiment Tracking and Model Registry.
    """

    def __init__(self, config_path="config.yaml"):
        self.config = load_config(config_path)
        self.experiment_name = self.config["mlflow"]["experiment_name"]
        self.tracking_uri = self.config["mlflow"]["tracking_uri"]
        self.best_model_path = self.config["models"]["best_model_path"]

        # Configure MLflow tracking
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)

    def get_models(self, y_train):
        """Builds candidate models with imbalance handling."""
        num_pos = np.sum(y_train == 1)
        num_neg = np.sum(y_train == 0)
        scale_pos_weight = float(num_neg) / float(max(1, num_pos))

        logger.info(f"Class distribution - Negative: {num_neg}, Positive: {num_pos}")
        logger.info(f"Calculated scale_pos_weight for XGBoost: {scale_pos_weight:.2f}")

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
                C=1.0,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=150,
                max_depth=12,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            "XGBoost": xgb.XGBClassifier(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            ),
        }
        return models

    def evaluate(self, model, X_valid, y_valid):
        """Computes evaluation metrics."""
        predictions = model.predict(X_valid)
        probabilities = model.predict_proba(X_valid)[:, 1]

        metrics = {
            "accuracy": float(accuracy_score(y_valid, predictions)),
            "precision": float(precision_score(y_valid, predictions, zero_division=0)),
            "recall": float(recall_score(y_valid, predictions, zero_division=0)),
            "f1_score": float(f1_score(y_valid, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_valid, probabilities)),
            "pr_auc": float(average_precision_score(y_valid, probabilities)),
        }

        return metrics, predictions, probabilities

    def train(self):
        logger.info("Initializing Data Preprocessing Pipeline...")
        pipeline = DataPipeline()
        X_train, X_valid, X_test, y_train, y_valid, preprocessor = pipeline.preprocess()

        models = self.get_models(y_train)

        best_model = None
        best_model_name = None
        best_score = -1.0
        all_results = {}

        for model_name, model in models.items():
            logger.info("=" * 60)
            logger.info(f"Training Candidate Model: {model_name}")
            logger.info("=" * 60)

            with mlflow.start_run(run_name=model_name):
                # Train model
                model.fit(X_train, y_train)

                # Evaluate model
                metrics, predictions, probabilities = self.evaluate(model, X_valid, y_valid)
                all_results[model_name] = metrics

                # Log parameters & metrics to MLflow
                mlflow.log_param("model_name", model_name)
                if hasattr(model, "get_params"):
                    params = model.get_params()
                    clean_params = {k: str(v) for k, v in params.items() if len(str(v)) < 250}
                    mlflow.log_params(clean_params)

                mlflow.log_metrics(metrics)

                # Log Model artifact
                try:
                    mlflow.sklearn.log_model(model, artifact_path="model")
                except Exception as e:
                    logger.warning(f"Could not log model artifact to MLflow: {e}")

                # Display Results
                print(f"\n--- {model_name} Evaluation ---")
                for k, v in metrics.items():
                    print(f"{k:15}: {v:.4f}")

                print("\nConfusion Matrix:")
                print(confusion_matrix(y_valid, predictions))

                print("\nClassification Report:")
                print(classification_report(y_valid, predictions, zero_division=0))

                # Track champion model based on ROC-AUC
                if metrics["roc_auc"] > best_score:
                    best_score = metrics["roc_auc"]
                    best_model = model
                    best_model_name = model_name

        # Save Champion Model
        logger.info("=" * 60)
        logger.info(f"Champion Model Selected: {best_model_name} with ROC-AUC = {best_score:.4f}")
        os.makedirs(os.path.dirname(self.best_model_path), exist_ok=True)
        joblib.dump(best_model, self.best_model_path)
        logger.info(f"Best model saved successfully to {self.best_model_path}")

        return best_model_name, best_score, all_results


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train()