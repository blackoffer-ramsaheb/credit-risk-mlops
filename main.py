import argparse
import os
import sys

from src.utils import setup_logger, load_config

logger = setup_logger("MainCLI")


def run_pipeline():
    logger.info("Executing End-to-End Credit Risk Data Preprocessing Pipeline...")
    from src.data_pipeline import DataPipeline
    pipeline = DataPipeline()
    pipeline.preprocess()
    logger.info("Data Pipeline executed successfully.")


def run_training():
    logger.info("Executing Model Training and MLflow Experimentation...")
    from src.train import ModelTrainer
    trainer = ModelTrainer()
    trainer.train()
    logger.info("Model Training executed successfully.")


def run_drift():
    logger.info("Executing Data Drift Detection...")
    from src.drift import DriftDetector
    detector = DriftDetector()
    detector.detect_drift()
    logger.info("Data Drift Detection executed successfully.")


def run_api():
    logger.info("Starting FastAPI Production Server...")
    import uvicorn
    config = load_config()
    uvicorn.run("src.api:app", host=config["api"]["host"], port=config["api"]["port"], reload=True)


def run_dashboard():
    logger.info("Launching Streamlit Interactive Web Application...")
    os.system("streamlit run app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Credit Risk MLOps System CLI")

    parser.add_argument(
        "--mode",
        default="pipeline",
        choices=["pipeline", "train", "drift", "api", "dashboard"],
        help="Select execution mode: pipeline, train, drift, api, dashboard"
    )

    args = parser.parse_args()

    if args.mode == "pipeline":
        run_pipeline()

    elif args.mode == "train":
        run_training()

    elif args.mode == "drift":
        run_drift()

    elif args.mode == "api":
        run_api()

    elif args.mode == "dashboard":
        run_dashboard()