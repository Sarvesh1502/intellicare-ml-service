import pandas as pd
from app.preprocessing.windows import SlidingWindowGenerator

def test_window_shape_and_target():
    rows=[]
    for i in range(15): rows.append({'patient_id':'p1','timestamp':f'2026-01-01T{i:02d}:00:00Z','f1':float(i),'deterioration':int(i>=14)})
    df=pd.DataFrame(rows)
    X,y,_=SlidingWindowGenerator(sequence_length=12,prediction_horizon=3).build(df,['f1'])
    assert X.shape==(1,12,1)
    assert y.tolist()==[1]
