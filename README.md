# IntelliCare ML Service

FastAPI service that trains, evaluates, serves and explains five patient-deterioration risk models for
the IntelliCare research prototype:

Logistic Regression · Random Forest · LSTM · GRU · LSTM with Temporal Attention

**Scientific status:** all data is synthetic. Results are not clinical evidence and the models are not a
medical device.

## Pipeline

```
generator / CSV adapter → dataset & target validation (hard gate) → patient-level split (seeded, disjoint)
→ causal forward-fill within patient → train-only median imputation + standardisation
→ sliding windows (configurable length, horizon) → aggregated features (LR, RF) | sequences (LSTM, GRU, Attention)
→ class-weighted training → threshold tuned on validation F1 → single held-out test evaluation
→ artifacts + manifest (staged, then promoted) → inference without retraining → SHAP / attention
```

| Module | Role |
|---|---|
| `app/data/generator.py` | **The** synthetic generator. `synthetic-v1` reproduces the original data exactly; `synthetic-v2` (default for training) uses a latent deterioration process with missingness. |
| `app/data/adapter.py` | CSV/PSV/Parquet loading; required columns, timestamps, duplicates, numeric features, binary two-class target. |
| `app/preprocessing/` | split, forward-fill, `Preprocessor` (fit on train only), windows (`legacy` and `event_state` labels), aggregated features |
| `app/training/pipeline.py` | `run_experiment(config)`; used by the CLI and by background jobs |
| `app/evaluation/metrics.py` | accuracy, precision, recall, F1, specificity, ROC-AUC, PR-AUC, Brier, confusion matrix, ROC/PR curves, calibration |
| `app/explainability/` | exact linear SHAP (LR), TreeSHAP (RF), attention summaries |
| `app/inference/engine.py` | loads a version's manifest and artifacts; per-model thresholds and risk bands |
| `app/main.py` | API |

### Label definitions

- **synthetic-v2 (`event_state`)**: `deteriorated` is 0 before and 1 from the onset of a deterioration event.
  The event occurs when a hidden severity process crosses a patient-specific threshold; vitals are noisy,
  partially missing evidence of it. A window ending at hour *t* is positive if onset happens in
  (*t*, *t*+horizon]. Windows already after onset are excluded; negatives need the full horizon observed.
- **synthetic-v1 (legacy)**: row label = a fixed severity formula of the next 3 hours' observed vitals.
  This makes the task nearly trivial (~0.99 ROC-AUC). It is kept only so the shipped artifacts stay
  reproducible. Known defect: 35 SpO₂ values exceed 100%.

## Run locally

```bash
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt -r requirements-dev.txt
pytest -v
uvicorn app.main:app --port 8000                        # http://127.0.0.1:8000/docs
```

## Train (produces `artifacts/<dataset_version>/`)

```bash
python -m training.train --config configs/config.yaml   # all five models on synthetic-v2
python -m training.train --models logistic_regression random_forest   # quick classical-only run
```

Edit `configs/config.yaml` for window length, horizon, cohort size, hyperparameters, or `source: file`
with `path:` to train on your own CSV (columns: patient_id, timestamp, six vitals, binary target).
Then commit `artifacts/synthetic-v2/` and set `INTELLICARE_MODEL_VERSION=synthetic-v2`.

Reference result for the classical models on synthetic-v2 (default config, 45 held-out test patients,
1,922 windows, 105 positive):

| Model | ROC-AUC | PR-AUC | F1 | Recall | Precision | Accuracy |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.884 | 0.345 | 0.376 | 0.533 | 0.290 | 0.903 |
| Random Forest | 0.868 | 0.241 | 0.353 | 0.619 | 0.247 | 0.876 |

The deep models have not been trained on v2 yet. Note the 90% accuracy alongside an F1 of 0.38:
accuracy alone is misleading here.

## API

`GET /health` is public. Everything else requires `X-API-Key: $ML_API_KEY` when that variable is set.

| Endpoint | Purpose |
|---|---|
| `GET /health` | readiness: served version, loaded models, load errors, auth/training flags |
| `POST /predict` | documented contract in `app/schemas.py` (`PredictionResponse`); optional `model_version` |
| `GET /experiments?version=` | metrics (incl. ROC curve, confusion matrix), hyperparameters, split/window counts |
| `GET /explain/global?version=` | model-level mean \|SHAP\| (LR, RF) and mean attention (LSTM-Attention) |
| `POST /validate` | data-quality report for records |
| `GET /datasets/{version}/export` | the exact synthetic cohort (with split) for the IntelliCare app |
| `POST /train`, `GET /jobs`, `GET /jobs/{id}` | background training (subprocess) when `ML_ALLOW_TRAINING=true` |
| `GET /models`, `POST /reload` | available versions; reload artifacts after training |

## Deploy

See `render.yaml` and the main app's `docs/DEPLOY_RENDER.md`. Environment variables: `docs/ENVIRONMENT.md`
in the main app repo. `train_phase3.py`, `HANDOVER_README.txt` and `LOCAL_VERIFICATION_REPORT.md` are kept
as historical records of how the v1 artifacts were produced and verified.
