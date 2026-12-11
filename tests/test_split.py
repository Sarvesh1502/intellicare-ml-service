import pandas as pd
from app.preprocessing.split import patient_level_split

def test_patient_level_split_has_zero_overlap():
    df=pd.DataFrame({'patient_id':[f'p{i}' for i in range(20) for _ in range(2)],'x':range(40)})
    tr,va,te=patient_level_split(df,seed=42)
    a,b,c=set(tr.patient_id),set(va.patient_id),set(te.patient_id)
    assert not a&b and not a&c and not b&c
    assert len(a)+len(b)+len(c)==20
