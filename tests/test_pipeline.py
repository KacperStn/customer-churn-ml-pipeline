"""Unit and integration tests for the Customer Churn Data Engineering & ML Pipeline."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src.etl import clean_customers, engineer_features, run_etl, validate_schema
from src.generate_data import generate_raw_dataset
from src.predict import assign_risk_tier, run_batch_predictions
from src.train import train_and_evaluate


def test_validate_schema_raises_on_missing_columns() -> None:
    incomplete_df = pd.DataFrame({"customer_id": ["CUST-00001"], "tenure_months": [12]})
    with pytest.raises(ValueError, match="missing required columns"):
        validate_schema(incomplete_df)


def test_clean_customers_fixes_quality_issues(tmp_path: Path) -> None:
    raw_csv = tmp_path / "raw.csv"
    generate_raw_dataset(num_customers=200, seed=7, output_path=raw_csv)
    raw_df = pd.read_csv(raw_csv)

    clean_df, report = clean_customers(raw_df)

    assert len(clean_df) == 200
    assert report["duplicates_removed"] > 0
    assert report["remaining_null_values"] == 0
    assert (clean_df["monthly_charges"] > 0).all()
    assert set(clean_df["contract_type"].unique()).issubset(
        {"Month-to-Month", "One Year", "Two Year"}
    )


def test_engineer_features_adds_expected_columns(tmp_path: Path) -> None:
    raw_csv = tmp_path / "raw.csv"
    generate_raw_dataset(num_customers=100, seed=11, output_path=raw_csv)
    clean_df, _ = clean_customers(pd.read_csv(raw_csv))
    features_df = engineer_features(clean_df)

    for col in ("avg_spend_per_month", "tickets_per_month", "is_new_customer", "high_value_flag"):
        assert col in features_df.columns
        assert features_df[col].isna().sum() == 0


def test_assign_risk_tier() -> None:
    assert assign_risk_tier(0.85) == "High"
    assert assign_risk_tier(0.55) == "Medium"
    assert assign_risk_tier(0.20) == "Low"


def test_end_to_end_pipeline(tmp_path: Path) -> None:
    raw_csv = tmp_path / "customers_raw.csv"
    db_path = tmp_path / "warehouse.db"
    quality_path = tmp_path / "quality.json"
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    predictions_csv = tmp_path / "predictions.csv"

    # 1. Generate raw data
    generate_raw_dataset(num_customers=400, seed=42, output_path=raw_csv)
    assert raw_csv.exists()

    # 2. Run ETL into SQLite warehouse
    quality_report = run_etl(
        raw_csv_path=raw_csv,
        db_path=db_path,
        quality_report_path=quality_path,
    )
    assert quality_report["clean_row_count"] == 400
    assert quality_path.exists()

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
    assert {"raw_customers", "clean_customers", "customer_features"}.issubset(tables)

    # 3. Train & evaluate models
    metrics_report = train_and_evaluate(
        db_path=db_path,
        model_path=model_path,
        metrics_path=metrics_path,
        seed=42,
    )
    assert model_path.exists()
    assert metrics_path.exists()
    best_model = metrics_report["best_model"]
    assert best_model in {"logistic_regression", "random_forest"}
    assert metrics_report["models"][best_model]["test_roc_auc"] > 0.65

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics["best_model"] == best_model

    # 4. Run batch predictions
    preds_df = run_batch_predictions(
        db_path=db_path,
        model_path=model_path,
        output_csv_path=predictions_csv,
    )
    assert predictions_csv.exists()
    assert len(preds_df) == 400
    assert preds_df["churn_probability"].between(0.0, 1.0).all()
    assert set(preds_df["risk_tier"].unique()).issubset({"Low", "Medium", "High"})

    with sqlite3.connect(db_path) as conn:
        pred_count = conn.execute("SELECT COUNT(*) FROM churn_predictions").fetchone()[0]
    assert pred_count == 400
