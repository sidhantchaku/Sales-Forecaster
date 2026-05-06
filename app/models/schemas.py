from pydantic import BaseModel, ConfigDict, Field


class TrainResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    states_trained: int
    registry_path: str
    trained_at: str
    model_counts: dict[str, int]
    comparison: dict


class PredictRequest(BaseModel):
    state: str = Field(..., examples=["Alabama"])


class ForecastRow(BaseModel):
    state: str
    date: str
    predicted_sales: float


class PredictResponse(BaseModel):
    state: str
    model: str
    forecast: list[ForecastRow]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_registry_exists: bool
    trained_at: str | None = None
    states_count: int = 0


class StateListResponse(BaseModel):
    states: list[str]


class MetricsResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    trained_at: str | None = None
    selection_strategy: str | None = None
    model_counts: dict[str, int] = {}
    comparison: dict


class DataSummaryResponse(BaseModel):
    rows: int
    states_count: int
    start_date: str
    end_date: str
    sample_states: list[str]
    frequency: str


class TrainingStatusResponse(BaseModel):
    registry_exists: bool
    trained_states_count: int
    partial_artifact_states: list[str]
    latest_artifact_state: str | None = None
    latest_artifact_time: str | None = None
