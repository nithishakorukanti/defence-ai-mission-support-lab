from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Mission AI Risk API", version="0.1.0")

ROOT = Path(__file__).resolve().parents[1]
MODEL = joblib.load(ROOT / "models" / "mission_risk_model.joblib")
FEATURES = [
    line.strip()
    for line in (ROOT / "models" / "feature_columns.txt").read_text(encoding="utf-8").splitlines()
    if line.strip()
]


class MissionRequest(BaseModel):
    intel_confidence: float = Field(ge=0, le=1)
    supply_stability: float = Field(ge=0, le=1)
    terrain_complexity: float = Field(ge=0, le=1)
    signal_noise: float = Field(ge=0, le=1)
    unit_readiness: float = Field(ge=0, le=1)
    weather_severity: float = Field(ge=0, le=1)
    historical_success_rate: float = Field(ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "ok", "model": "mission_risk_model"}


@app.post("/assess")
def assess(req: MissionRequest):
    frame = pd.DataFrame([req.model_dump()])[FEATURES]
    risk = float(MODEL.predict_proba(frame)[:, 1][0])
    band = "low" if risk < 0.30 else "medium" if risk < 0.60 else "high"
    return {
        "disruption_risk": round(risk, 6),
        "risk_band": band,
        "recommendation": "Proceed with monitoring" if band == "low" else "Escalate review with mission analyst",
    }
