from threading import Lock
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from app import config
from app.models.schemas import (
    DataSummaryResponse,
    HealthResponse,
    MetricsResponse,
    PredictRequest,
    PredictResponse,
    StateListResponse,
    TrainingStatusResponse,
    TrainResponse,
)
from app.services.data_processing import load_prepared_data
from app.services.training_service import list_states, model_comparison, predict_state, registry_summary, train_all_models

router = APIRouter()
_train_lock = Lock()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if not config.REGISTRY_PATH.exists():
        return HealthResponse(status="ok", model_registry_exists=False)
    summary = registry_summary()
    return HealthResponse(
        status="ok",
        model_registry_exists=True,
        trained_at=summary.get("trained_at"),
        states_count=summary.get("states_count", 0),
    )


@router.post("/train", response_model=TrainResponse)
def train() -> TrainResponse:
    if not _train_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Training is already running")
    try:
        registry = train_all_models()
        return TrainResponse(
            status="trained",
            states_trained=len(registry["states"]),
            registry_path=str(config.REGISTRY_PATH),
            trained_at=registry["trained_at"],
            model_counts=registry.get("model_counts", {}),
            comparison=model_comparison(),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        _train_lock.release()


@router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    try:
        return PredictResponse(**predict_state(request.state))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/states", response_model=StateListResponse)
def states() -> StateListResponse:
    try:
        return StateListResponse(states=list_states())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    try:
        summary = registry_summary()
        return MetricsResponse(
            trained_at=summary.get("trained_at"),
            selection_strategy=summary.get("selection_strategy"),
            model_counts=summary.get("model_counts", {}),
            comparison=model_comparison(),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/data-summary", response_model=DataSummaryResponse)
def data_summary() -> DataSummaryResponse:
    try:
        df = load_prepared_data()
        states = sorted(df["state"].unique().tolist())
        return DataSummaryResponse(
            rows=len(df),
            states_count=len(states),
            start_date=df["date"].min().date().isoformat(),
            end_date=df["date"].max().date().isoformat(),
            sample_states=states[:12],
            frequency=config.WEEKLY_FREQUENCY,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/training-status", response_model=TrainingStatusResponse)
def training_status() -> TrainingStatusResponse:
    state_dirs = [path for path in config.MODEL_DIR.glob("*") if path.is_dir()]
    state_dirs = sorted(state_dirs, key=lambda path: path.stat().st_mtime)
    latest = state_dirs[-1] if state_dirs else None
    latest_time = None
    if latest:
        latest_time = datetime.fromtimestamp(latest.stat().st_mtime, tz=timezone.utc).isoformat()
    return TrainingStatusResponse(
        registry_exists=config.REGISTRY_PATH.exists(),
        trained_states_count=len(state_dirs),
        partial_artifact_states=[path.name.replace("_", " ") for path in state_dirs],
        latest_artifact_state=latest.name.replace("_", " ") if latest else None,
        latest_artifact_time=latest_time,
    )
