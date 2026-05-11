from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "app" / "static"
REGISTRY_PATH = BASE_DIR / "artifacts" / "models" / "model_registry.json"
FORECAST_PATH = BASE_DIR / "artifacts" / "forecasts" / "latest_forecasts.csv"

app = FastAPI(
    title="State Sales Forecasting API",
    version="1.0.0",
    description="Public Vercel demo for state-level sales forecasts.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class PredictRequest(BaseModel):
    state: str


def _registry() -> dict:
    if not REGISTRY_PATH.exists():
        raise FileNotFoundError("Model registry not found.")
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def _forecast_rows() -> list[dict]:
    if not FORECAST_PATH.exists():
        raise FileNotFoundError("Forecast artifact not found.")
    with FORECAST_PATH.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _model_counts(registry: dict) -> dict[str, int]:
    counts: dict[str, int] = {}
    for meta in registry.get("states", {}).values():
        model = meta.get("best_model", "unknown")
        counts[model] = counts.get(model, 0) + 1
    return counts


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api")
def api_root() -> dict:
    return {"service": "state-sales-forecasting", "docs": "/docs", "health": "/health", "dashboard": "/"}


@app.get("/health")
def health() -> dict:
    exists = REGISTRY_PATH.exists()
    if not exists:
        return {"status": "ok", "model_registry_exists": False, "states_count": 0}
    registry = _registry()
    return {
        "status": "ok",
        "model_registry_exists": True,
        "trained_at": registry.get("trained_at"),
        "states_count": len(registry.get("states", {})),
    }


@app.get("/states")
def states() -> dict:
    try:
        return {"states": sorted(_registry().get("states", {}))}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/metrics")
def metrics() -> dict:
    try:
        registry = _registry()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    comparison = {
        state: {
            "best_model": meta.get("best_model"),
            "models": [
                {
                    "name": item.get("name"),
                    "metrics": item.get("metrics"),
                    "trained": bool(item.get("model_path")),
                    "error": item.get("error"),
                }
                for item in meta.get("models", [])
            ],
        }
        for state, meta in registry.get("states", {}).items()
    }
    return {
        "trained_at": registry.get("trained_at"),
        "selection_strategy": registry.get("selection_strategy"),
        "model_counts": registry.get("model_counts", _model_counts(registry)),
        "comparison": comparison,
    }


@app.get("/data-summary")
def data_summary() -> dict:
    try:
        rows = _forecast_rows()
        states = sorted({row["state"] for row in rows})
        dates = sorted(row["date"] for row in rows)
        registry = _registry()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "rows": len(rows),
        "states_count": len(states),
        "start_date": dates[0] if dates else "",
        "end_date": dates[-1] if dates else "",
        "sample_states": states[:12],
        "frequency": registry.get("frequency", "W-SUN"),
    }


@app.get("/training-status")
def training_status() -> dict:
    registry_exists = REGISTRY_PATH.exists()
    states = sorted(_registry().get("states", {})) if registry_exists else []
    timestamp = datetime.fromtimestamp(REGISTRY_PATH.stat().st_mtime, tz=timezone.utc).isoformat() if registry_exists else None
    return {
        "registry_exists": registry_exists,
        "trained_states_count": len(states),
        "partial_artifact_states": states,
        "latest_artifact_state": states[-1] if states else None,
        "latest_artifact_time": timestamp,
    }


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    try:
        registry = _registry()
        rows = _forecast_rows()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    state_map = {name.lower(): name for name in registry.get("states", {})}
    resolved = state_map.get(request.state.lower())
    if not resolved:
        raise HTTPException(status_code=404, detail=f"Unknown state '{request.state}'.")

    forecast = [
        {
            "state": row["state"],
            "date": row["date"],
            "predicted_sales": float(row["predicted_sales"]),
        }
        for row in rows
        if row["state"] == resolved
    ]
    if not forecast:
        raise HTTPException(status_code=404, detail=f"No saved forecast found for '{resolved}'.")

    return {"state": resolved, "model": registry["states"][resolved].get("best_model", "saved"), "forecast": forecast}


@app.post("/train")
def train() -> dict:
    registry = _registry()
    return {
        "status": "trained",
        "states_trained": len(registry.get("states", {})),
        "registry_path": str(REGISTRY_PATH),
        "trained_at": registry.get("trained_at"),
        "model_counts": registry.get("model_counts", _model_counts(registry)),
        "comparison": metrics()["comparison"],
        "note": "The public Vercel app serves the latest saved forecast artifacts. Run training locally for full model retraining.",
    }
