"""End-to-end orchestration entrypoint for the Customer Churn ML Pipeline."""

from __future__ import annotations

import argparse
import logging

from src.config import DEFAULT_NUM_CUSTOMERS, RANDOM_SEED, ensure_directories
from src.etl import run_etl
from src.generate_data import generate_raw_dataset
from src.predict import run_batch_predictions
from src.train import train_and_evaluate

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the end-to-end Customer Churn Data Engineering & ML Pipeline."
    )
    parser.add_argument(
        "--num-customers",
        type=int,
        default=DEFAULT_NUM_CUSTOMERS,
        help="Number of synthetic customer records to generate (default: 2500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()

    ensure_directories()

    logger.info("Step 1/4: Generating raw dataset (Bronze)...")
    generate_raw_dataset(num_customers=args.num_customers, seed=args.seed)

    logger.info("Step 2/4: Running ETL & feature engineering (Bronze -> Silver -> Gold)...")
    quality_report = run_etl()

    logger.info("Step 3/4: Training and evaluating ML models...")
    metrics_report = train_and_evaluate(seed=args.seed)

    logger.info("Step 4/4: Running batch churn predictions...")
    predictions_df = run_batch_predictions()

    best_model = metrics_report["best_model"]
    best_auc = metrics_report["models"][best_model]["test_roc_auc"]
    logger.info(
        "Pipeline finished! Cleaned %d customers | Best model: %s (Test ROC-AUC: %.4f) | High-risk customers: %d",
        quality_report["clean_row_count"],
        best_model,
        best_auc,
        int((predictions_df["risk_tier"] == "High").sum()),
    )


if __name__ == "__main__":
    main()
