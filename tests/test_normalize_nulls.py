import numpy as np
from app.inference.engine import _normalize

META={'features':['a','b'],'impute_values':[10.0,20.0],'mean':[10.0,20.0],'scale':[2.0,4.0]}

def test_null_is_imputed_not_zero():
    z=_normalize([{'values':{'a':None,'b':24.0}}],META)
    assert z[0,0]==0.0          # imputed with training mean -> z-score 0
    assert z[0,1]==1.0

def test_real_zero_is_preserved():
    z=_normalize([{'values':{'a':0.0,'b':20.0}}],META)
    assert z[0,0]==-5.0
