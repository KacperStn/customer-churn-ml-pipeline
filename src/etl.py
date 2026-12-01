"""ETL pipeline implementing Bronze -> Silver -> Gold tables in SQLite."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    QUALITY_REPORT_PATH,
    RAW_CUSTOMERS_CSV,
    REQUIRED_RAW_COLUMNS,
    WAREHOUSE_DB,
)

logger = logging.getLogger(__name__)

CANONICAL_CONTRACT_MAP = {
    "month-to-month": "Month-to-Month",
    "one year": "One Year",
    "two year": "Two Year",
}

CANONICAL_INTERNET_MAP = {
    "fiber optic": "Fiber Optic",
    "dsl": "DSL",
    "none": "None",
}


def validate_schema(df: pd.DataFrame) -> None:
    """Ensure all required columns exist in the raw dataframe."""
    missing_cols = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Raw dataset is missing required columns: {missing_cols}")


def clean_customers(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw customer data (Silver layer) and return a data quality report."""
    validate_schema(raw_df)
    df = raw_df.copy()

    raw_row_count = int(len(df))
    duplicate_count = int(df.duplicated(subset=["customer_id"]).sum())
    missing_total_charges = int(df["total_charges"].isna().sum())
    missing_usage_hours = int(df["avg_weekly_usage_hours"].isna().sum())
    invalid_monthly_charges = int((df["monthly_charges"] <= 0).sum())

    # 1. Deduplicate by primary key
    df = df.drop_duplicates(subset=["customer_id"], keep="first").copy()

    # 2. Standardize categorical text values
    df["contract_type"] = (
        df["contract_type"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda val: CANONICAL_CONTRACT_MAP.get(val, val.title()))
    )
    df["internet_service"] = (
        df["internet_service"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda val: CANONICAL_INTERNET_MAP.get(val, val.title()))
    )
    df["payment_method"] = df["payment_method"].astype(str).str.strip().str.title()

    # 3. Repair invalid monthly charges (<= 0) using median of valid values
    valid_charges_median = float(df.loc[df["monthly_charges"] > 0, "monthly_charges"].median())
    df.loc[df["monthly_charges"] <= 0, "monthly_charges"] = round(valid_charges_median, 2)

    # 4. Impute missing total_charges from monthly_charges * tenure_months
    missing_total_mask = df["total_charges"].isna()
    df.loc[missing_total_mask, "total_charges"] = (
        df.loc[missing_total_mask, "monthly_charges"]
        * df.loc[missing_total_mask, "tenure_months"]
    ).round(2)

    # 5. Impute missing weekly usage hours with median
    usage_median = float(df["avg_weekly_usage_hours"].median())
    df["avg_weekly_usage_hours"] = df["avg_weekly_usage_hours"].fillna(round(usage_median, 1))

    # 6. Enforce clean data types
    df["tenure_months"] = df["tenure_months"].astype(int)
    df["support_tickets"] = df["support_tickets"].astype(int)
    df["churned"] = df["churned"].astype(int)
    df["monthly_charges"] = df["monthly_charges"].astype(float).round(2)
    df["total_charges"] = df["total_charges"].astype(float).round(2)
    df["avg_weekly_usage_hours"] = df["avg_weekly_usage_hours"].astype(float).round(1)

    quality_report: dict[str, Any] = {
        "raw_row_count": raw_row_count,
        "clean_row_count": int(len(df)),
        "duplicates_removed": duplicate_count,
        "missing_total_charges_imputed": missing_total_charges,
        "missing_usage_hours_imputed": missing_usage_hours,
        "invalid_monthly_charges_repaired": invalid_monthly_charges,
        "remaining_null_values": int(df.isna().sum().sum()),
        "churn_rate": round(float(df["churned"].mean()), 4),
    }
    return df, quality_report


def engineer_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Create Gold-layer ML features from cleaned customer records."""
    df = clean_df.copy()
    safe_tenure = df["tenure_months"].clip(lower=1)

    df["avg_spend_per_month"] = (df["total_charges"] / safe_tenure).round(2)
    df["tickets_per_month"] = (df["support_tickets"] / safe_tenure).round(4)
    df["is_new_customer"] = (df["tenure_months"] <= 6).astype(int)

    high_value_threshold = float(df["monthly_charges"].quantile(0.75))
    df["high_value_flag"] = (df["monthly_charges"] >= high_value_threshold).astype(int)
    return df


def run_etl(
    raw_csv_path: Path = RAW_CUSTOMERS_CSV,
    db_path: Path = WAREHOUSE_DB,
    quality_report_path: Path = QUALITY_REPORT_PATH,
) -> dict[str, Any]:
    """Execute Bronze -> Silver -> Gold ETL and persist tables to SQLite."""
    raw_df = pd.read_csv(raw_csv_path)
    clean_df, quality_report = clean_customers(raw_df)
    features_df = engineer_features(clean_df)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        raw_df.to_sql("raw_customers", conn, if_exists="replace", index=False)
        clean_df.to_sql("clean_customers", conn, if_exists="replace", index=False)
        features_df.to_sql("customer_features", conn, if_exists="replace", index=False)

    quality_report_path.parent.mkdir(parents=True, exist_ok=True)
    quality_report_path.write_text(json.dumps(quality_report, indent=2), encoding="utf-8")

    logger.info(
        "ETL complete: %d raw rows -> %d clean feature rows saved to %s",
        quality_report["raw_row_count"],
        quality_report["clean_row_count"],
        db_path,
    )
    return quality_report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_etl()
