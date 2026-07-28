import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, List, Any, Optional
import pandas as pd

try:
    from src.predict import CreditRiskPredictor
    from src.drift import DriftDetector
    from src.utils import load_config
except ImportError:
    from predict import CreditRiskPredictor
    from drift import DriftDetector
    from utils import load_config

app = FastAPI(
    title="Credit Risk Assessment MLOps API",
    version="1.0.0",
    description="Production MLOps Service for Credit Risk Prediction, Batch Assessment, and Data Drift Monitoring."
)

config = load_config()

_predictor: Optional[CreditRiskPredictor] = None


def get_predictor():
    global _predictor
    if _predictor is None:
        try:
            _predictor = CreditRiskPredictor()
        except Exception as e:
            raise HTTPException(
                status_code=503,
                detail=f"Model Predictor not initialized. Please train model first: {e}"
            )
    return _predictor


class PredictionRequest(BaseModel):
    data: Dict[str, Any] = Field(
        ...,
        example={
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
            "OCCUPATION_TYPE": "Managers",
            "CNT_FAM_MEMBERS": 2,
        }
    )


class BatchPredictionRequest(BaseModel):
    data: List[Dict[str, Any]]


@app.get("/")
def root():
    return {
        "service": "Credit Risk MLOps API",
        "status": "Running",
        "version": "1.0.0",
        "documentation": "/docs",
        "endpoints": ["/health", "/predict", "/batch_predict", "/model_info", "/drift"]
    }


@app.get("/health")
def health():
    model_exists = os.path.exists(config["models"]["best_model_path"])
    preprocessor_exists = os.path.exists(config["models"]["preprocessor_path"])
    return {
        "status": "Healthy" if (model_exists and preprocessor_exists) else "Model files pending",
        "model_loaded": model_exists,
        "preprocessor_loaded": preprocessor_exists,
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        predictor = get_predictor()
        result = predictor.predict(request.data)
        return {
            "success": True,
            "assessment": result
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Inference error: {str(e)}"
        )


@app.post("/batch_predict")
def batch_predict(request: BatchPredictionRequest):
    try:
        predictor = get_predictor()
        df = pd.DataFrame(request.data)
        result_df = predictor.batch_predict(df)
        return {
            "success": True,
            "total_records": len(result_df),
            "predictions": result_df.to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Batch inference error: {str(e)}"
        )


@app.get("/model_info")
def model_info():
    model_path = config["models"]["best_model_path"]
    return {
        "model_name": "Credit Risk Classifier",
        "version": "1.0.0",
        "target": config["preprocessing"]["target"],
        "experiment_name": config["mlflow"]["experiment_name"],
        "model_artifact_path": model_path,
        "model_available": os.path.exists(model_path)
    }


@app.get("/drift")
def check_drift():
    try:
        detector = DriftDetector()
        success, report_file = detector.detect_drift()
        return {
            "success": success,
            "report_file": report_file,
            "message": "Data drift evaluation report generated."
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Data drift evaluation error: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api:app",
        host=config["api"]["host"],
        port=config["api"]["port"],
        reload=True
    )