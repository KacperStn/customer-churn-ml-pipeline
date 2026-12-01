"""Train, compare, and persist churn prediction models from the Gold table."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_SIZE,
    WAREHOUSE_DB,
)

logger = logging.getLogger(__name__)


def build_preprocessor() -> ColumnTransformer:
    """Create the feature preprocessing ColumnTransformer."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def get_candidate_models(seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Return candidate scikit-learn classifiers to benchmark."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=seed,
        ),
    }


def train_and_evaluate(
    db_path: Path = WAREHOUSE_DB,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train candidate pipelines, select the best via CV ROC-AUC, and save artifacts."""
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM customer_features", conn)

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_columns]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=seed,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results: dict[str, dict[str, float]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for model_name, estimator in get_candidate_models(seed=seed).items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        results[model_name] = {
            "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores.std()), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        }
        fitted_pipelines[model_name] = pipeline
        logger.info(
            "Model '%s' | CV ROC-AUC: %.4f | Test ROC-AUC: %.4f | Test F1: %.4f",
            model_name,
            results[model_name]["cv_roc_auc_mean"],
            results[model_name]["test_roc_auc"],
            results[model_name]["test_f1"],
        )

    best_model_name = max(results, key=lambda name: results[name]["cv_roc_auc_mean"])
    best_pipeline = fitted_pipelines[best_model_name]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    report = {
        "best_model": best_model_name,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "models": results,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info("Saved best model '%s' to %s", best_model_name, model_path)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    train_and_evaluate()
