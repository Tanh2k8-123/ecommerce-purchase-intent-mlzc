"""FastAPI real-time inference service for E-Commerce Purchase Intent Prediction.

Uses the shared `features.engineer_features()` pipeline and serves calibrated purchase
probabilities plus a 3-tier `marketing_action` recommendation.

Run locally:
    uv run uvicorn predict:app --host 0.0.0.0 --port 7860 --reload
"""

from __future__ import annotations

import json
import os
import pickle
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from features import engineer_features, get_feature_columns

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "purchase_intent_model.bin"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

HIGH_INTENT_THRESHOLD = float(os.getenv("HIGH_INTENT_THRESHOLD", "0.75"))
NUM_COLS, CAT_COLS = get_feature_columns()
ALL_FEATURE_COLS = NUM_COLS + CAT_COLS


class PurchaseIntentService:
    def __init__(self) -> None:
        self.pipeline = None
        self.metadata: dict = {}
        self.threshold: float = 0.40
        self.model_name: str = "unloaded"

    def load(self) -> None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. Run `uv run python train.py` first."
            )
        with MODEL_PATH.open("rb") as f:
            self.pipeline = pickle.load(f)

        if METADATA_PATH.exists():
            self.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            self.model_name = self.metadata.get("model_name", "purchase_intent_model")
            self.threshold = float(
                os.getenv("PURCHASE_THRESHOLD", str(self.metadata.get("optimal_threshold", 0.40)))
            )
        else:
            self.model_name = "purchase_intent_model"
            self.threshold = float(os.getenv("PURCHASE_THRESHOLD", "0.40"))

    def predict_probabilities(self, sessions: list[dict]) -> list[float]:
        if self.pipeline is None:
            raise RuntimeError("Model is not loaded.")
        df_raw = pd.DataFrame(sessions)
        df_feat = engineer_features(df_raw)[ALL_FEATURE_COLS]
        probs = self.pipeline.predict_proba(df_feat)[:, 1]
        return [round(float(p), 4) for p in probs]


service = PurchaseIntentService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    service.load()
    yield


app = FastAPI(
    title="E-Commerce Purchase Intent Prediction API",
    description=(
        "Predicts in real time whether an online shopping session will end in a purchase "
        "(`revenue = 1`) and recommends a 3-tier marketing action (`no_action`, "
        "`target_with_incentive`, or `high_intent_no_discount`). Built for ML Zoomcamp 2026 Capstone 2."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class SessionFeatures(BaseModel):
    administrative: int = Field(3, ge=0, description="Number of administrative pages visited.")
    administrative_duration: float = Field(85.0, ge=0.0, description="Time spent on administrative pages (sec).")
    informational: int = Field(1, ge=0, description="Number of informational pages visited.")
    informational_duration: float = Field(40.0, ge=0.0, description="Time spent on informational pages (sec).")
    product_related: int = Field(32, ge=0, description="Number of product pages visited.")
    product_related_duration: float = Field(1240.5, ge=0.0, description="Time spent on product pages (sec).")
    bounce_rates: float = Field(0.005, ge=0.0, le=1.0, description="Average bounce rate of pages visited.")
    exit_rates: float = Field(0.015, ge=0.0, le=1.0, description="Average exit rate of pages visited.")
    page_values: float = Field(24.5, ge=0.0, description="Average Google Analytics page value visited.")
    special_day: float = Field(0.0, ge=0.0, le=1.0, description="Closeness to a special holiday (0 to 1).")
    month: Literal["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"] = Field(
        "Nov", description="Month of the shopping session."
    )
    operating_systems: int = Field(2, ge=1, description="Operating system category code.")
    browser: int = Field(2, ge=1, description="Browser category code.")
    region: int = Field(1, ge=1, description="Geographic region code.")
    traffic_type: int = Field(2, ge=1, description="Traffic source category code.")
    visitor_type: Literal["Returning_Visitor", "New_Visitor", "Other"] = Field(
        "Returning_Visitor", description="Visitor segment."
    )
    weekend: bool = Field(False, description="Whether the session occurred on a weekend.")


class BatchSessionRequest(BaseModel):
    sessions: list[SessionFeatures] = Field(..., min_length=1, max_length=128)


class PredictResponse(BaseModel):
    purchase_probability: float
    will_purchase: bool
    threshold_used: float
    marketing_action: Literal["no_action", "target_with_incentive", "high_intent_no_discount"]
    model_name: str
    latency_ms: float


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    count: int
    total_latency_ms: float


def _decide_action(prob: float, threshold: float) -> Literal[
    "no_action", "target_with_incentive", "high_intent_no_discount"
]:
    if prob >= HIGH_INTENT_THRESHOLD:
        return "high_intent_no_discount"
    if prob >= threshold:
        return "target_with_incentive"
    return "no_action"


def _format_prediction(prob: float, latency_ms: float) -> PredictResponse:
    return PredictResponse(
        purchase_probability=prob,
        will_purchase=prob >= service.threshold,
        threshold_used=service.threshold,
        marketing_action=_decide_action(prob, service.threshold),
        model_name=service.model_name,
        latency_ms=round(latency_ms, 2),
    )


@app.get("/")
def root() -> dict:
    return {
        "service": "E-Commerce Purchase Intent Predictor",
        "model_name": service.model_name,
        "docs_url": "/docs",
        "health_url": "/health",
        "endpoints": ["POST /predict", "POST /predict/batch", "GET /model-info"],
    }


@app.get("/health")
def health() -> dict:
    if service.pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": service.model_name,
    }


@app.get("/model-info")
def model_info() -> dict:
    return {
        "model_name": service.model_name,
        "decision_threshold": service.threshold,
        "high_intent_threshold": HIGH_INTENT_THRESHOLD,
        "metadata": service.metadata,
    }


@app.post("/predict", response_model=PredictResponse)
def predict_single(payload: SessionFeatures) -> PredictResponse:
    t0 = time.perf_counter()
    prob = service.predict_probabilities([payload.model_dump()])[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return _format_prediction(prob, latency_ms)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchSessionRequest) -> BatchPredictResponse:
    t0 = time.perf_counter()
    records = [item.model_dump() for item in payload.sessions]
    probs = service.predict_probabilities(records)
    total_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = total_ms / len(probs)
    predictions = [_format_prediction(p, per_item_ms) for p in probs]
    return BatchPredictResponse(
        predictions=predictions,
        count=len(predictions),
        total_latency_ms=round(total_ms, 2),
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("predict:app", host="0.0.0.0", port=port)

