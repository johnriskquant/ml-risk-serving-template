#app/main.py
import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import PatientFeatures, PredictionResponse

MODEL_PATH = Path("artifacts/model.joblib")
META_PATH = Path("artifacts/metadata.json")

# Holds our loaded model and metadata in memory while the server is running
state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- Runs ONCE when the server starts ---
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found at {MODEL_PATH}. Run 'python -m src.train' first.")

    state["pipeline"] = joblib.load(MODEL_PATH)
    state["metadata"] = json.loads(META_PATH.read_text()) if META_PATH.exists() else {"model_version": "unknown"}
    yield
    # --- Runs ONCE when the server shuts down ---
    state.clear()


app = FastAPI(
    title="Risk Scoring Inference API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    """Used by Docker and cloud load balancers to verify the server is alive and ready."""
    return {
        "status": "healthy",
        "model_loaded": "pipeline" in state,
        "model_version": state.get("metadata", {}).get("model_version"),
    }

@app.post("/predict", response_model=PredictionResponse)
def predict_single(payload: PatientFeatures):
    """Score a single record in real time."""
    try:
        # 1. Convert validated Pydantic object -> 1-row pandas DataFrame
        input_df = pd.DataFrame([payload.model_dump()])

        # 2. Run the full scikit-learn pipeline (feature engineering + preprocessing + XGBoost)
        prob = float(state["pipeline"].predict_proba(input_df)[0, 1])

        # 3. Apply decision threshold & business risk buckets
        pred = int(prob >= 0.5)
        if prob >= 0.70:
            tier = "High"
        elif prob >= 0.35:
            tier = "Moderate"
        else:
            tier = "Low"

        return PredictionResponse(
            probability=round(prob, 4),
            prediction=pred,
            risk_tier=tier,
            model_version=state["metadata"].get("model_version", "0.1.0"),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failure: {exc}")


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(payloads: list[PatientFeatures]):
    """Score multiple records in one vectorized pass (ideal for portfolio/batch scoring)."""
    if not payloads:
        return []
    try:
        input_df = pd.DataFrame([item.model_dump() for item in payloads])
        probs = state["pipeline"].predict_proba(input_df)[:, 1]
        version = state["metadata"].get("model_version", "0.1.0")

        results = []
        for prob in probs:
            p = float(prob)
            tier = "High" if p >= 0.70 else ("Moderate" if p >= 0.35 else "Low")
            results.append(
                PredictionResponse(
                    probability=round(p, 4),
                    prediction=int(p >= 0.5),
                    risk_tier=tier,
                    model_version=version,
                )
            )
        return results
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch inference failure: {exc}")