"""Shared feature engineering and preprocessing schema for E-Commerce Purchase Intent.

Importing this module from both `train.py` and `predict.py` eliminates training-serving skew.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RAW_NUMERIC_COLS = [
    "administrative",
    "administrative_duration",
    "informational",
    "informational_duration",
    "product_related",
    "product_related_duration",
    "bounce_rates",
    "exit_rates",
    "page_values",
    "special_day",
    "weekend",
]

RAW_CATEGORICAL_COLS = [
    "month",
    "visitor_type",
    "operating_systems",
    "browser",
    "region",
    "traffic_type",
]

ENGINEERED_NUMERIC_COLS = [
    "total_pages",
    "total_duration",
    "avg_product_time_per_page",
    "product_page_share",
    "exit_minus_bounce",
    "has_page_value",
    "log_page_values",
    "log_product_duration",
    "is_peak_month",
]

PEAK_SHOPPING_MONTHS = {"Nov", "May", "Dec", "Oct"}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain clickstream features from raw session columns without data leakage."""
    out = df.copy()

    # Cast nominal integer IDs to string categories so models never treat them as ordinal numbers
    for col in RAW_CATEGORICAL_COLS:
        out[col] = out[col].astype(str).str.strip()

    out["weekend"] = out["weekend"].astype(int)

    # Engagement totals & intensity ratios
    out["total_pages"] = (
        out["administrative"] + out["informational"] + out["product_related"]
    )
    out["total_duration"] = (
        out["administrative_duration"]
        + out["informational_duration"]
        + out["product_related_duration"]
    )
    out["avg_product_time_per_page"] = out["product_related_duration"] / (
        out["product_related"] + 1.0
    )
    out["product_page_share"] = out["product_related"] / (out["total_pages"] + 1.0)
    out["exit_minus_bounce"] = out["exit_rates"] - out["bounce_rates"]

    # High-signal monetization & log-skewed indicators
    out["has_page_value"] = (out["page_values"] > 0).astype(int)
    out["log_page_values"] = np.log1p(np.clip(out["page_values"], 0.0, None))
    out["log_product_duration"] = np.log1p(np.clip(out["product_related_duration"], 0.0, None))

    # Seasonality flag (Q4 / Black Friday / May peaks observed in EDA)
    out["is_peak_month"] = out["month"].isin(PEAK_SHOPPING_MONTHS).astype(int)

    return out


def get_feature_columns() -> tuple[list[str], list[str]]:
    return RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS, RAW_CATEGORICAL_COLS

