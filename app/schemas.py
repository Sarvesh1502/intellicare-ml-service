"""Request/response contracts. PredictionResponse is the documented /predict contract."""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TimePoint(BaseModel):
    timestamp: str
    values: Dict[str, float | None]


class PredictionRequest(BaseModel):
    patient_id: str
    timestamp: str
    model: str = "lstm_attention"
    model_version: Optional[str] = None  # defaults to INTELLICARE_MODEL_VERSION
    time_series: List[TimePoint]


class PredictionResponse(BaseModel):
    risk_score: float = Field(description="Model probability of the positive class, 0..1 (uncalibrated)")
    risk_level: str = Field(description="HIGH >= decision_threshold; MODERATE >= moderate_threshold; else LOW")
    decision_threshold: Optional[float] = None
    moderate_threshold: Optional[float] = None
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    sequence_length: Optional[int] = None
    prediction_horizon: Optional[int] = None
    model_key: Optional[str] = None
    model_name: str
    model_version: str
    patient_id: Optional[str] = None
    timestamp: str
    feature_contributions: List[Dict[str, Any]] = []
    explanation_method: str = "SHAP unavailable for this model"
    explanation_units: Optional[str] = None
    explanation_base_value: Optional[float] = None
    correlation_id: Optional[str] = None
    attention_weights: List[float] = []
    status: str = "EXPERIMENTAL"
    data_mode: str = "SYNTHETIC"


class ValidationRequest(BaseModel):
    records: List[Dict[str, Any]]


class ValidationResponse(BaseModel):
    total_records: int
    unique_patients: int
    missing_values: Dict[str, int]
    duplicate_records: int
    invalid_values: Dict[str, int]
    time_range: Dict[str, Optional[str]]
    feature_statistics: Dict[str, Dict[str, float]]
    operations: List[str]


class TrainRequest(BaseModel):
    dataset_version: str = "synthetic-v2"
    generator: Optional[Dict[str, Any]] = None
    sequence_length: int = 12
    prediction_horizon: int = 6
    models: Optional[List[str]] = None
    seed: int = 42
    deep: Optional[Dict[str, Any]] = None
