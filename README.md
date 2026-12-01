# Customer Churn ML Pipeline

[![CI](https://github.com/KacperStn/customer-churn-ml-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/KacperStn/customer-churn-ml-pipeline/actions/workflows/ci.yml)

An end-to-end **Data Engineering & Machine Learning** portfolio project that demonstrates how raw, messy customer data flows through a Medallion-style SQLite warehouse (`Bronze → Silver → Gold`), powers scikit-learn model training and evaluation, and outputs batch churn risk predictions back to the warehouse.

## Architecture

```mermaid
flowchart LR
    A[Synthetic Raw CSV<br/>Bronze Layer] --> B[Schema Validation<br/>& Data Cleaning]
    B --> C[(SQLite Warehouse<br/>clean_customers<br/>Silver Layer)]
    C --> D[Feature Engineering]
    D --> E[(SQLite Warehouse<br/>customer_features<br/>Gold Layer)]
    E --> F[Model Training & 5-Fold CV<br/>LogReg vs Random Forest]
    F --> G[Best Model Artifact<br/>churn_model.joblib]
    E --> H[Batch Scoring Pipeline]
    G --> H
    H --> I[(SQLite: churn_predictions<br/>& CSV Export)]
```

## Key Data Engineering & ML Concepts Covered

- **Medallion Data Architecture (Bronze / Silver / Gold)** implemented in a lightweight SQLite data warehouse (`data/warehouse/churn_warehouse.db`).
- **Automated Data Quality & Cleaning**: detects and repairs duplicates, missing `total_charges` and usage metrics, invalid negative charges, and inconsistent categorical text formatting — emitting a JSON audit log (`reports/data_quality_report.json`).
- **Feature Engineering**: derives behavioral features (`avg_spend_per_month`, `tickets_per_month`, `is_new_customer`, `high_value_flag`).
- **Leakage-Free ML Pipelines**: uses `scikit-learn` `ColumnTransformer` + `Pipeline` so preprocessing is fit only on training folds.
- **Model Benchmarking**: compares `LogisticRegression` and `RandomForestClassifier` using 5-fold Stratified Cross-Validation (ROC-AUC) and logs holdout metrics (`reports/metrics.json`).
- **Batch Inference & Serving**: scores customers, assigns `High` / `Medium` / `Low` churn risk tiers, and writes results back to both SQLite (`churn_predictions`) and CSV.
- **Automated Testing & CI**: `pytest` unit/integration tests plus a GitHub Actions workflow (`.github/workflows/ci.yml`).

## Project Structure

```text
customer-churn-ml-pipeline/
├── .github/workflows/ci.yml    # Automated pytest + end-to-end pipeline CI
├── src/
│   ├── config.py               # Centralized paths, schemas, and ML parameters
│   ├── generate_data.py        # Reproducible raw customer CSV generator (Bronze)
│   ├── etl.py                  # Validation, cleaning, feature engineering, SQLite load
│   ├── train.py                # Model comparison, evaluation, and serialization
│   ├── predict.py              # Batch scoring and risk-tier assignment
│   └── run_pipeline.py         # Single CLI entrypoint for the full workflow
├── tests/
│   └── test_pipeline.py        # Unit and end-to-end integration tests
├── pyproject.toml
└── requirements.txt
```

## Quick Start

### 1. Clone the repository & install dependencies

```bash
git clone https://github.com/KacperStn/customer-churn-ml-pipeline.git
cd customer-churn-ml-pipeline

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the full end-to-end pipeline

```bash
python -m src.run_pipeline --num-customers 2500 --seed 42
```

You can also run each stage independently:

```bash
python -m src.generate_data
python -m src.etl
python -m src.train
python -m src.predict
```

### 3. Run the test suite

```bash
pytest -v
```

## Outputs Generated

| Artifact | Path | Description |
|---|---|---|
| Raw data (Bronze) | `data/raw/customers_raw.csv` | Synthetic raw dataset with intentional data quality issues |
| SQLite Warehouse | `data/warehouse/churn_warehouse.db` | Tables: `raw_customers`, `clean_customers`, `customer_features`, `churn_predictions` |
| Data Quality Report | `reports/data_quality_report.json` | Counts of duplicates removed, nulls imputed, and invalid values fixed |
| Model Metrics | `reports/metrics.json` | 5-fold CV and holdout test metrics for each candidate model |
| Trained Model | `models/churn_model.joblib` | Best-performing scikit-learn `Pipeline` |
| Batch Predictions | `data/predictions/churn_predictions.csv` | Customer churn probabilities and risk tiers sorted highest-risk first |

## Example Warehouse Query

Once the pipeline has run, you can query the SQLite warehouse directly:

```sql
SELECT
    risk_tier,
    COUNT(*) AS customer_count,
    ROUND(AVG(monthly_charges), 2) AS avg_monthly_revenue,
    ROUND(AVG(churn_probability), 3) AS avg_churn_prob
FROM churn_predictions
GROUP BY risk_tier
ORDER BY avg_churn_prob DESC;
```

## Ideas for Extending This Project

- Replace SQLite with **DuckDB** or **PostgreSQL** and export Parquet files.
- Orchestrate the four stages with **Apache Airflow** or **Prefect**.
- Track experiments and model versions with **MLflow**.
- Add a **FastAPI** endpoint for real-time single-customer churn scoring.
