from pydantic import BaseModel, Field
from typing import Any, List, Dict, Optional

class TimePoint(BaseModel):
    timestamp: str
    values: Dict[str, float | None]

class PredictionRequest(BaseModel):
    patient_id: str
    timestamp: str
    model: str = "lstm_attention"
    time_series: List[TimePoint]

class PredictionResponse(BaseModel):
    risk_score: float
    risk_level: str
    decision_threshold: Optional[float] = None
    moderate_threshold: Optional[float] = None
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    model_name: str
    model_version: str
    timestamp: str
    feature_contributions: List[Dict[str, Any]] = []
    explanation_method: str = "SHAP unavailable for this model"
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
