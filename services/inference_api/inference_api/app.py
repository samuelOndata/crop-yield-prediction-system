from datetime import datetime
from io import BytesIO
import joblib
import os
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from psycopg2.extras import RealDictCursor
from pydantic import BaseModel
from typing import Optional

from shared.storage.minio import get_client
from shared.storage.database import get_db_connection, save_prediction

import logging
from shared.logger import setup_logger

setup_logger()
logger = logging.getLogger(__name__)

BUCKET_NAME  = os.getenv("BUCKET_NAME", "model-storage")
CHAMPION_KEY = "champion/champion_pipeline.joblib"

description = """
## 🌾 AgriYield AI Inference API
Predicting crop yields using state-of-the-art machine learning models.

### 📊 Model Info
This API uses the current **Champion Model** registered in our MLflow registry to ensure high-accuracy predictions.
"""

app = FastAPI(
    title="AgriYield AI Inference API",
    version="1.0",
    description=description,
)


# ─────────────────────────────────────────────
# Load champion model from MinIO at startup
# ─────────────────────────────────────────────

_model = None


def _load_champion():
    client = get_client()
    buffer = BytesIO()
    client.download_fileobj(BUCKET_NAME, CHAMPION_KEY, buffer)
    buffer.seek(0)
    return joblib.load(buffer)


try:
    _model = _load_champion()
    logger.info("✅ Champion model loaded from MinIO")
except Exception as e:
    logger.error(f"⚠️  Model failed to load: {e}")


def get_model():
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run the training pipeline first.")
    return _model


# ─────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────

# Explicit list of feature columns — keeps actual out of the model input
FEATURE_COLS = [
    "avg_temperature", "total_rainfall",
    "avg_solar_radiation", "avg_humidity", "clay_content", "nitrogen",
    "ph", "organic_carbon", "crop", "season", "state",
]


class FeatureRequest(BaseModel):
    avg_temperature:     float
    total_rainfall:      float
    avg_solar_radiation: float
    avg_humidity:        float
    clay_content:        float
    nitrogen:            float
    ph:                  float
    organic_carbon:      float
    crop:                str
    season:              str
    state:               str
    actual:              Optional[float] = None   # ground truth from test set, None for manual predictions


class PredictionResponse(BaseModel):
    prediction:   float
    predicted_at: str


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.get("/")
def home():
    return {"message": "Crop Yield API is running 🌾. 🚀 Quick Start Interactive Docs: Go to [/docs](/docs) to test the endpoints directly."}


@app.get("/health")
def health():
    try:
        conn = get_db_connection()
        conn.close()
        db_status = "ok"
    except Exception as e:
        db_status = f"error: {e}"

    return {
        "model_loaded": _model is not None,
        "database":     db_status,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(data: FeatureRequest, model=Depends(get_model)):
    features   = {col: getattr(data, col) for col in FEATURE_COLS}
    prediction = float(model.predict(pd.DataFrame([features]))[0])

    try:
        save_prediction(
            input_data    = features,
            prediction    = prediction,
            actual        = data.actual,
        )
    except Exception as e:
        logger.error(f"⚠️  Could not save prediction: {e}")

    return PredictionResponse(
        prediction   = prediction,
        predicted_at = datetime.utcnow().isoformat(),
    )


@app.get("/predictions")
def get_all_predictions():
    try:
        conn   = get_db_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute("SELECT * FROM predictions ORDER BY created_at DESC")
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        return rows
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))