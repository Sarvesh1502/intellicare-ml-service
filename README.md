# IntelliCare ML Service

Research-grade time-series ML service scaffold for clinical deterioration risk prediction.

**Scientific status:** training is pending authorized research-dataset integration. No clinical metrics or validation results are included.

## Pipeline
DatasetAdapter -> DataValidator -> Preprocessor -> PatientLevelSplit -> SlidingWindowGenerator -> Baseline/Deep Model -> Evaluation -> PredictionEngine

## Models
- Logistic Regression baseline
- Random Forest baseline
- LSTM
- GRU
- LSTM + Temporal Attention

## Run
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

POST `/predict` accepts a patient_id, timestamp and time_series. POST `/validate` validates an uploaded tabular payload. Training is exposed through the training modules rather than the inference service.


## Update (round 2)
* `/predict` orders observations chronologically, validates timestamps (ISO 8601; duplicates and mixed timezone/naive rejected with 422) and uses the 12 most recent observations. Responses include `window_start` / `window_end`.
* `risk_level` is model-specific: HIGH >= the model's manifest threshold, MODERATE >= 0.5 x threshold, otherwise LOW. See `docs/risk-classification.md`.
* Run everything with real dependencies on Windows: `.\run_verification.ps1` (Python 3.12). 81 pytest items are expected (13 original + 68 new).
