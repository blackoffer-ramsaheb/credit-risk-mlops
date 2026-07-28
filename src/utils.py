import os
import logging
import yaml


def load_config(config_path="config.yaml"):
    """Loads YAML configuration file."""
    if not os.path.exists(config_path):
        # Fallback to root path if executed from src/
        parent_config = os.path.join(os.path.dirname(os.path.dirname(__file__)), config_path)
        if os.path.exists(parent_config):
            config_path = parent_config
        else:
            raise FileNotFoundError(f"Configuration file not found at {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def setup_logger(name="credit_risk_mlops", level=logging.INFO):
    """Sets up a standardized logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
