from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.routes.forecast import router
from app.utils.logging import configure_logging

configure_logging()
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="State Sales Forecasting API",
    version="1.0.0",
    description="Forecast next 8 weeks of state-level sales using SARIMA, Prophet, XGBoost, and LSTM candidates.",
)
app.include_router(router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api")
def api_root() -> dict:
    return {"service": "state-sales-forecasting", "docs": "/docs", "health": "/health", "dashboard": "/"}
