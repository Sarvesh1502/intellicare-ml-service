from fastapi import FastAPI, HTTPException, Request
from app.schemas import PredictionRequest, PredictionResponse, ValidationRequest, ValidationResponse
from app.validation import validate_dataframe
from app.inference.engine import TrainedModelPredictionEngine
from app.inference.ordering import order_observations
import pandas as pd, os, json, math, uuid
from pathlib import Path

app=FastAPI(title='IntelliCare ML Service',version='1.0.0')
ART=Path(os.getenv('INTELLICARE_ARTIFACT_DIR',Path(__file__).resolve().parents[1]/'artifacts'))
MODEL_NAMES=['logistic_regression','random_forest','lstm','gru','lstm_attention']

# Load the existing artifacts once at process startup. This makes /health a real
# readiness check rather than a static response and does not retrain anything.
_loaded_models={}
_load_error=None
try:
    for _name in MODEL_NAMES:
        _loaded_models[_name]=TrainedModelPredictionEngine(ART,_name)
except Exception as _exc:
    _load_error=str(_exc)

@app.get('/health')
def health():
    if _load_error or len(_loaded_models)!=len(MODEL_NAMES):
        return {
            'ok':False,
            'service':'intellicare-ml-service',
            'status':'UNAVAILABLE',
            'dataset':'synthetic-v1',
            'loaded_models':sorted(_loaded_models.keys()),
            'error':_load_error or 'trained_artifacts_not_fully_loaded',
            'scientific_label':'Synthetic-data experiment — not clinical evidence.'
        }
    return {
        'ok':True,
        'service':'intellicare-ml-service',
        'status':'EXPERIMENTAL',
        'dataset':'synthetic-v1',
        'loaded_models':sorted(_loaded_models.keys()),
        'model_artifacts_loaded':True,
        'scientific_label':'Synthetic-data experiment — not clinical evidence.'
    }

@app.get('/experiments')
def experiments():
    p=ART/'manifest.json'
    if not p.exists(): return {'experiments':[]}
    m=json.load(open(p));
    for r in m['results']:
        if 'metrics' in r:
            r['metrics']['roc_curve']['thresholds']=[None if x is None or not math.isfinite(float(x)) else x for x in r['metrics']['roc_curve']['thresholds']]
    return {'experiments':[{'experiment_id':'EXP-SYNTH-001-'+r['model'].upper().replace(' ','-'),'dataset_version':m['dataset_id'],'model':r['model'],'version':r['version'],'status':r['status'],'metrics':r['metrics']} for r in m['results']]}

@app.post('/validate',response_model=ValidationResponse)
def validate(req:ValidationRequest): return validate_dataframe(pd.DataFrame(req.records))

@app.post('/predict',response_model=PredictionResponse)
def predict(req:PredictionRequest, request: Request):
    # Validate at the API boundary so callers receive actionable errors rather
    # than internal NumPy/model exceptions.
    model=(req.model or 'lstm_attention').strip().lower()
    if model not in MODEL_NAMES:
        raise HTTPException(status_code=422,detail='Unsupported model. Choose one of: '+', '.join(MODEL_NAMES))
    if not req.time_series:
        raise HTTPException(status_code=422,detail='time_series must contain at least 12 observations')
    if len(req.time_series)<12:
        raise HTTPException(status_code=422,detail='At least 12 observations are required for trained inference')
    required=set(_loaded_models[model].meta['features'])
    for index, point in enumerate(req.time_series):
        values=point.values or {}
        missing=sorted(required-set(values))
        if missing:
            raise HTTPException(status_code=422,detail=f'time_series[{index}].values is missing required features: '+', '.join(missing))
        for feature in required:
            value=values[feature]
            if value is not None and not math.isfinite(float(value)):
                raise HTTPException(status_code=422,detail=f'time_series[{index}].values.{feature} must be finite or null')
    # Timestamps: every observation must be a valid, unique ISO 8601 date-time. Nothing is
    # discarded silently; the engine then orders chronologically and uses the 12 most recent.
    try:
        order_observations(req.time_series)
    except ValueError as e:
        raise HTTPException(status_code=422,detail=str(e))
    correlation_id=request.headers.get('x-correlation-id') or str(uuid.uuid4())
    try:
        engine=_loaded_models[model]
        result=engine.predict(req.time_series)
        result['timestamp']=req.timestamp
        result['correlation_id']=correlation_id
    except ValueError as e:
        raise HTTPException(status_code=422,detail=str(e))
    except Exception:
        # Keep internal details out of client-facing errors.
        raise HTTPException(status_code=500,detail='Prediction failed. Check service logs using the correlation ID.')
    return result
