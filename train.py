"""Reproducible training script for E-Commerce Purchase Intent Prediction.

Trains the tuned LightGBM champion pipeline selected in `notebook.ipynb`:
  - Shared clickstream feature engineering (`features.py`)
  - Stratified 60/20/20 split (`random_state=42`) on deduplicated UCI dataset (12,205 rows)
  - 5-Fold Stratified CV stability check (ROC-AUC & PR-AUC)
  - Validation decision threshold optimization for F1
  - Single held-out Test evaluation + artifact export (`models/purchase_intent_model.bin`)

Usage:
    uv run python train.py
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from features import engineer_features, get_feature_columns

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "online_shoppers_clean.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "purchase_intent_model.bin"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

RANDOM_STATE = 42


def load_and_split_data(
    data_path: Path = DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not data_path.exists():
        print(f"[data] {data_path} not found. Running data/download_data.py ...")
        from data.download_data import main as download_main

        download_main()

    df = pd.read_csv(data_path).drop_duplicates().reset_index(drop=True)
    df_feat = engineer_features(df)

    df_full_train, df_test = train_test_split(
        df_feat,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df_feat["revenue"],
    )
    df_train, df_val = train_test_split(
        df_full_train,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=df_full_train["revenue"],
    )
    return (
        df_train.reset_index(drop=True),
        df_val.reset_index(drop=True),
        df_full_train.reset_index(drop=True),
        df_test.reset_index(drop=True),
    )


def build_pipeline(
    n_estimators: int = 300,
    num_leaves: int = 15,
    learning_rate: float = 0.03,
    min_child_samples: int = 40,
) -> Pipeline:
    num_cols, cat_cols = get_feature_columns()
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    clf = LGBMClassifier(
        n_estimators=n_estimators,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        min_child_samples=min_child_samples,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def evaluate_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": round(float(threshold), 2),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train(
    n_estimators: int = 300,
    num_leaves: int = 15,
    learning_rate: float = 0.03,
    min_child_samples: int = 40,
) -> dict:
    num_cols, cat_cols = get_feature_columns()
    feat_cols = num_cols + cat_cols

    df_train, df_val, df_full_train, df_test = load_and_split_data()
    print(
        f"[split] train={len(df_train):,}, val={len(df_val):,}, "
        f"full_train={len(df_full_train):,}, test={len(df_test):,}"
    )

    # 1. Fit on train (60%) and find optimal F1 decision threshold on validation (20%)
    val_pipe = build_pipeline(n_estimators, num_leaves, learning_rate, min_child_samples)
    val_pipe.fit(df_train[feat_cols], df_train["revenue"].values)
    val_probs = val_pipe.predict_proba(df_val[feat_cols])[:, 1]

    best_thr, best_f1 = 0.50, -1.0
    for thr in np.linspace(0.15, 0.75, 61):
        score = f1_score(df_val["revenue"].values, (val_probs >= thr).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = round(float(thr), 2)

    val_metrics = evaluate_at_threshold(df_val["revenue"].values, val_probs, best_thr)

    # 2. 5-Fold Stratified CV on full_train (80%) for stability check
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_res = cross_validate(
        build_pipeline(n_estimators, num_leaves, learning_rate, min_child_samples),
        df_full_train[feat_cols],
        df_full_train["revenue"].values,
        cv=cv,
        scoring=["roc_auc", "average_precision"],
        n_jobs=-1,
    )

    # 3. Retrain final champion on full_train (80%) and evaluate ONCE on held-out test (20%)
    t0 = time.perf_counter()
    final_pipe = build_pipeline(n_estimators, num_leaves, learning_rate, min_child_samples)
    final_pipe.fit(df_full_train[feat_cols], df_full_train["revenue"].values)
    train_seconds = round(time.perf_counter() - t0, 2)

    test_probs = final_pipe.predict_proba(df_test[feat_cols])[:, 1]
    test_metrics = evaluate_at_threshold(df_test["revenue"].values, test_probs, best_thr)

    # Collect test threshold curve snapshots (for business ROI / threshold documentation)
    threshold_curve = [
        evaluate_at_threshold(df_test["revenue"].values, test_probs, float(t))
        for t in [0.20, 0.30, 0.35, 0.40, best_thr, 0.50, 0.60, 0.70, 0.75]
    ]

    # Top 10 feature importances
    feat_names = [
        n.replace("num__", "").replace("cat__", "")
        for n in final_pipe.named_steps["prep"].get_feature_names_out()
    ]
    importances = final_pipe.named_steps["clf"].feature_importances_
    top_features = [
        {"feature": feat_names[i], "importance": int(importances[i])}
        for i in np.argsort(importances)[::-1][:10]
    ]

    # Single-session CPU latency benchmark
    sample_df = df_test[feat_cols].iloc[:100]
    t_inf = time.perf_counter()
    for i in range(len(sample_df)):
        final_pipe.predict_proba(sample_df.iloc[i : i + 1])
    avg_latency_ms = round(((time.perf_counter() - t_inf) / len(sample_df)) * 1000.0, 2)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as f:
        pickle.dump(final_pipe, f)

    size_mb = round(MODEL_PATH.stat().st_size / (1024 * 1024), 3)

    metadata = {
        "model_name": "LightGBM (leaves=15, lr=0.03, mcs=40) + Clickstream Features",
        "dataset": "UCI Online Shoppers Purchasing Intention (ID 468, deduplicated)",
        "split": {
            "train": len(df_train),
            "val": len(df_val),
            "test": len(df_test),
            "seed": RANDOM_STATE,
        },
        "hyperparameters": {
            "n_estimators": n_estimators,
            "num_leaves": num_leaves,
            "learning_rate": learning_rate,
            "min_child_samples": min_child_samples,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        "optimal_threshold": best_thr,
        "cv5_roc_auc_mean": round(float(cv_res["test_roc_auc"].mean()), 4),
        "cv5_roc_auc_std": round(float(cv_res["test_roc_auc"].std()), 4),
        "cv5_pr_auc_mean": round(float(cv_res["test_average_precision"].mean()), 4),
        "cv5_pr_auc_std": round(float(cv_res["test_average_precision"].std()), 4),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "top_features": top_features,
        "threshold_curve_test": threshold_curve,
        "train_seconds": train_seconds,
        "cpu_latency_ms_per_session": avg_latency_ms,
        "artifact_path": "models/purchase_intent_model.bin",
        "artifact_size_mb": size_mb,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== Capstone 2 Champion Model Results ===")
    print(f"  5-Fold CV ROC-AUC  : {metadata['cv5_roc_auc_mean']:.4f} +/- {metadata['cv5_roc_auc_std']:.4f}")
    print(f"  5-Fold CV PR-AUC   : {metadata['cv5_pr_auc_mean']:.4f} +/- {metadata['cv5_pr_auc_std']:.4f}")
    print(f"  Optimal Threshold  : {best_thr:.2f} (Val F1={val_metrics['f1']:.4f})")
    print(
        f"  Test ROC-AUC / PR  : {test_metrics['roc_auc']:.4f} / {test_metrics['pr_auc']:.4f}"
    )
    print(
        f"  Test F1 / P / R    : {test_metrics['f1']:.4f} / "
        f"{test_metrics['precision']:.4f} / {test_metrics['recall']:.4f}"
    )
    print(f"  Test Accuracy      : {test_metrics['accuracy']:.4f}")
    print(f"  Artifact saved     : {MODEL_PATH} ({size_mb} MB, {avg_latency_ms} ms/session)")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train E-Commerce Purchase Intent LightGBM model.")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--min-child-samples", type=int, default=40)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(
        n_estimators=args.n_estimators,
        num_leaves=args.num_leaves,
        learning_rate=args.learning_rate,
        min_child_samples=args.min_child_samples,
    )


if __name__ == "__main__":
    main()
