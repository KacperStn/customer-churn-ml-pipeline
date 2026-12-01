"""Generate a realistic synthetic raw customer dataset (Bronze layer).

Includes intentional data quality issues (missing values, duplicates, invalid
charges, inconsistent string casing) so the ETL pipeline demonstrates real
cleaning and validation steps.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_NUM_CUSTOMERS, RANDOM_SEED, RAW_CUSTOMERS_CSV

logger = logging.getLogger(__name__)


def generate_raw_dataset(
    num_customers: int = DEFAULT_NUM_CUSTOMERS,
    seed: int = RANDOM_SEED,
    output_path: Path = RAW_CUSTOMERS_CSV,
) -> Path:
    """Create a synthetic raw customer CSV and return its path."""
    rng = np.random.default_rng(seed)

    customer_ids = [f"CUST-{idx:05d}" for idx in range(1, num_customers + 1)]
    tenure_months = rng.integers(1, 73, size=num_customers)

    contract_type = rng.choice(
        ["Month-to-Month", "One Year", "Two Year"],
        size=num_customers,
        p=[0.55, 0.25, 0.20],
    )
    payment_method = rng.choice(
        ["Electronic Check", "Credit Card", "Bank Transfer", "Mailed Check"],
        size=num_customers,
        p=[0.35, 0.25, 0.22, 0.18],
    )
    internet_service = rng.choice(
        ["Fiber Optic", "DSL", "None"],
        size=num_customers,
        p=[0.48, 0.34, 0.18],
    )

    base_charge = np.where(
        internet_service == "Fiber Optic",
        85.0,
        np.where(internet_service == "DSL", 55.0, 25.0),
    )
    monthly_charges = np.round(
        np.clip(base_charge + rng.normal(0, 12.0, size=num_customers), 18.0, 130.0),
        2,
    )
    total_charges = np.round(
        np.maximum(
            monthly_charges,
            monthly_charges * tenure_months + rng.normal(0, 20.0, size=num_customers),
        ),
        2,
    )

    support_tickets = rng.poisson(lam=1.6, size=num_customers)
    avg_weekly_usage_hours = np.round(
        np.clip(rng.normal(14.0, 5.5, size=num_customers), 0.5, 45.0),
        1,
    )

    # Underlying churn probability driven by realistic customer behavior signals
    logits = (
        -1.6
        + 1.35 * (contract_type == "Month-to-Month").astype(float)
        - 0.85 * (contract_type == "Two Year").astype(float)
        + 0.45 * (payment_method == "Electronic Check").astype(float)
        + 0.35 * (internet_service == "Fiber Optic").astype(float)
        + 0.022 * (monthly_charges - 65.0)
        - 0.040 * tenure_months
        + 0.38 * support_tickets
        - 0.055 * (avg_weekly_usage_hours - 14.0)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logits))
    churned = rng.binomial(1, churn_prob)

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "internet_service": internet_service,
            "support_tickets": support_tickets,
            "avg_weekly_usage_hours": avg_weekly_usage_hours,
            "churned": churned,
        }
    )

    # Inject realistic raw data quality issues for ETL cleaning
    missing_total_idx = rng.choice(num_customers, size=max(1, int(0.03 * num_customers)), replace=False)
    df.loc[missing_total_idx, "total_charges"] = np.nan

    missing_usage_idx = rng.choice(num_customers, size=max(1, int(0.02 * num_customers)), replace=False)
    df.loc[missing_usage_idx, "avg_weekly_usage_hours"] = np.nan

    invalid_charge_idx = rng.choice(num_customers, size=max(1, int(0.01 * num_customers)), replace=False)
    df.loc[invalid_charge_idx, "monthly_charges"] = -15.0

    messy_text_idx = rng.choice(num_customers, size=max(1, int(0.02 * num_customers)), replace=False)
    df.loc[messy_text_idx, "contract_type"] = "  month-to-month  "

    num_duplicates = max(1, int(0.02 * num_customers))
    duplicate_rows = df.sample(n=num_duplicates, random_state=seed)
    df = pd.concat([df, duplicate_rows], ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Generated %d raw rows (including duplicates) at %s", len(df), output_path)
    return output_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    generate_raw_dataset()
