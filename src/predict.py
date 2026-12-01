"""Batch scoring pipeline: score Gold customer features and publish predictions."""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    MODEL_PATH,
    NUMERIC_FEATURES,
    PREDICTIONS_CSV,
    WAREHOUSE_DB,
)

logger = logging.getLogger(__name__)


def assign_risk_tier(probability: float) -> str:
    """Map churn probability to a business-friendly risk tier."""
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


def run_batch_predictions(
    db_path: Path = WAREHOUSE_DB,
    model_path: Path = MODEL_PATH,
    output_csv_path: Path = PREDICTIONS_CSV,
) -> pd.DataFrame:
    """Load the trained model, score all customers, and store predictions."""
    model = joblib.load(model_path)

    with sqlite3.connect(db_path) as conn:
        features_df = pd.read_sql_query("SELECT * FROM customer_features", conn)

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = features_df[feature_columns]

    probabilities = model.predict_proba(X)[:, 1]
    predictions = model.predict(X)
    scored_at = datetime.now(timezone.utc).isoformat()

    output_df = pd.DataFrame(
        {
            "customer_id": features_df["customer_id"],
            "contract_type": features_df["contract_type"],
            "monthly_charges": features_df["monthly_charges"],
            "churn_probability": probabilities.round(4),
            "churn_prediction": predictions.astype(int),
            "risk_tier": [assign_risk_tier(float(p)) for p in probabilities],
            "scored_at": scored_at,
        }
    ).sort_values(by="churn_probability", ascending=False)

    with sqlite3.connect(db_path) as conn:
        output_df.to_sql("churn_predictions", conn, if_exists="replace", index=False)

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_csv_path, index=False)

    high_risk_count = int((output_df["risk_tier"] == "High").sum())
    logger.info(
        "Scored %d customers (%d High-risk) -> saved to SQLite & %s",
        len(output_df),
        high_risk_count,
        output_csv_path,
    )
    return output_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_batch_predictions()
