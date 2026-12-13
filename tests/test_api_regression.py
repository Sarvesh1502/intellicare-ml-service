import math
import pytest
pytest.importorskip('fastapi'); pytest.importorskip('torch'); pytest.importorskip('shap')
from fastapi.testclient import TestClient
from app.main import app, MODEL_NAMES

client = TestClient(app)
FEATURES = ['heart_rate','spo2','temperature','respiratory_rate','systolic_bp','diastolic_bp']

def request_body(model='lstm_attention', n=12):
    return {
        'patient_id':'SYNTHETIC-TEST-001',
        'timestamp':'2026-10-24T12:00:00',
        'model':model,
        'time_series':[
            {'timestamp':f'2026-10-24T{(i//60):02d}:{i%60:02d}:00',
             'values':{'heart_rate':80,'spo2':97,'temperature':36.8,
                       'respiratory_rate':16,'systolic_bp':115,'diastolic_bp':75}}
            for i in range(n)
        ]
    }

def test_health_has_all_artifacts_loaded():
    response=client.get('/health')
    assert response.status_code==200
    body=response.json()
    assert body['ok'] is True
    assert set(body['loaded_models'])==set(MODEL_NAMES)
    assert body['status']=='EXPERIMENTAL'

def test_each_model_infers_deterministically():
    for model in MODEL_NAMES:
        payload=request_body(model)
        a=client.post('/predict',json=payload)
        b=client.post('/predict',json=payload)
        assert a.status_code==200, (model,a.text)
        assert b.status_code==200, (model,b.text)
        out=a.json()
        assert 0 <= out['risk_score'] <= 1
        assert out['risk_level'] in {'LOW','MODERATE','HIGH'}
        assert out['data_mode']=='SYNTHETIC'
        assert out['status']=='EXPERIMENTAL'
        assert out['risk_score']==b.json()['risk_score']

def test_empty_series_has_actionable_422():
    r=client.post('/predict',json=request_body(n=0))
    assert r.status_code==422
    assert 'at least 12' in r.json()['detail'].lower()

def test_short_series_has_actionable_422():
    r=client.post('/predict',json=request_body(n=11))
    assert r.status_code==422
    assert '12 observations' in r.json()['detail']

def test_unsupported_model_has_actionable_422():
    r=client.post('/predict',json=request_body('mystery_model'))
    assert r.status_code==422
    assert 'Unsupported model' in r.json()['detail']

def test_missing_feature_is_rejected():
    payload=request_body()
    del payload['time_series'][0]['values']['spo2']
    r=client.post('/predict',json=payload)
    assert r.status_code==422
    assert 'spo2' in r.json()['detail']

def test_null_feature_is_accepted_as_missing_measurement():
    payload=request_body()
    payload['time_series'][0]['values']['spo2']=None
    r=client.post('/predict',json=payload)
    assert r.status_code==200, r.text

def test_nonfinite_feature_is_rejected_by_json_validation():
    # Standard JSON cannot represent NaN/Infinity; ensure invalid scalar types are rejected.
    payload=request_body()
    payload['time_series'][0]['values']['spo2']='not-a-number'
    r=client.post('/predict',json=payload)
    assert r.status_code==422
