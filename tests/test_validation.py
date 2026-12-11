import pandas as pd
from app.validation import validate_dataframe

def test_validation_detects_duplicate_and_invalid():
    df=pd.DataFrame([{'patient_id':'p1','timestamp':'2026-01-01T00:00:00Z','heart_rate':80,'spo2':98},{'patient_id':'p1','timestamp':'2026-01-01T00:00:00Z','heart_rate':300,'spo2':98}])
    r=validate_dataframe(df)
    assert r['duplicate_records']==1
    assert r['invalid_values']['heart_rate']==1
