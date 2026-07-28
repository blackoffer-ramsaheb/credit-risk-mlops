import os
import json
import numpy as np
import pandas as pd

try:
    from src.utils import load_config, setup_logger
except ImportError:
    from utils import load_config, setup_logger

logger = setup_logger("DriftDetector")


class DriftDetector:
    """
    Data Drift Monitoring engine comparing baseline reference data vs inference current data.
    """

    def __init__(self, config_path="config.yaml"):
        self.config = load_config(config_path)
        self.reference_path = self.config["data"]["reference_path"]
        self.current_path = self.config["data"]["current_path"]
        self.report_dir = self.config["drift"]["report_dir"]
        self.report_file = self.config["drift"]["report_file"]
        self.target = self.config["preprocessing"]["target"]
        self.id_col = self.config["preprocessing"]["id_col"]

    def load_data(self):
        if not os.path.exists(self.reference_path) or not os.path.exists(self.current_path):
            raise FileNotFoundError(
                f"Data files missing! Ensure {self.reference_path} and {self.current_path} exist."
            )
        logger.info(f"Loading reference dataset from {self.reference_path}...")
        reference = pd.read_csv(self.reference_path)
        logger.info(f"Loading current dataset from {self.current_path}...")
        current = pd.read_csv(self.current_path)

        cols_to_drop = [c for c in [self.id_col, self.target] if c in reference.columns]
        ref_features = reference.drop(columns=cols_to_drop, errors="ignore")
        curr_features = current.drop(columns=cols_to_drop, errors="ignore")

        common_cols = [c for c in ref_features.columns if c in curr_features.columns]
        return ref_features[common_cols], curr_features[common_cols]

    def detect_drift(self):
        ref_df, curr_df = self.load_data()
        os.makedirs(self.report_dir, exist_ok=True)

        logger.info("Executing Evidently Data Drift Report generation...")
        try:
            from evidently.report import Report
            from evidently.metric_preset import DataDriftPreset

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=ref_df, current_data=curr_df)
            report.save_html(self.report_file)
            logger.info(f"Data Drift HTML report successfully saved at: {self.report_file}")
            return True, self.report_file

        except Exception as e:
            logger.warning(f"Evidently default preset failed ({e}). Running fallback statistical drift detection...")
            return self._run_fallback_drift(ref_df, curr_df)

    def _run_fallback_drift(self, ref_df, curr_df):
        from scipy.stats import ks_2samp

        drift_results = {}
        drift_count = 0
        num_cols = ref_df.select_dtypes(include=[np.number]).columns

        for col in num_cols:
            r = ref_df[col].dropna()
            c = curr_df[col].dropna()
            if len(r) > 0 and len(c) > 0:
                stat, p_val = ks_2samp(r, c)
                is_drifted = p_val < 0.05
                if is_drifted:
                    drift_count += 1
                drift_results[col] = {
                    "ks_statistic": float(stat),
                    "p_value": float(p_val),
                    "drift_detected": bool(is_drifted)
                }

        summary = {
            "total_features": len(num_cols),
            "drifted_features": drift_count,
            "drift_share": float(drift_count) / float(max(1, len(num_cols))),
            "details": drift_results
        }

        json_path = os.path.join(self.report_dir, "drift_summary.json")
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=4)

        html_content = f"""
        <html>
        <head><title>Credit Risk Data Drift Report</title>
        <style>body {{ font-family: Arial; margin: 20px; }} table {{ border-collapse: collapse; width: 100%; }} th, td {{ border: 1px solid #ddd; padding: 8px; }} th {{ background-color: #4CAF50; color: white; }}</style>
        </head>
        <body>
        <h2>Credit Risk Data Drift Detection Summary</h2>
        <p>Total Numerical Features Evaluated: <b>{summary['total_features']}</b></p>
        <p>Features with Drift Detected: <b>{summary['drifted_features']}</b> (Share: {summary['drift_share']:.2%})</p>
        <table>
        <tr><th>Feature</th><th>KS Statistic</th><th>P-Value</th><th>Drift Detected</th></tr>
        """
        for feature, metrics in drift_results.items():
            color = "red" if metrics["drift_detected"] else "green"
            html_content += f"<tr><td>{feature}</td><td>{metrics['ks_statistic']:.4f}</td><td>{metrics['p_value']:.4e}</td><td style='color:{color}'>{metrics['drift_detected']}</td></tr>"

        html_content += "</table></body></html>"

        with open(self.report_file, "w") as f:
            f.write(html_content)

        logger.info(f"Fallback Data Drift report saved at: {self.report_file}")
        return True, self.report_file


if __name__ == "__main__":
    detector = DriftDetector()
    detector.detect_drift()