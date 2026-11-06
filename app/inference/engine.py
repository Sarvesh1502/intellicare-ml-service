from pathlib import Path
import json, joblib, numpy as np, torch
import shap
from app.models.sequence import LSTMClassifier, GRUClassifier
from app.models.attention import TemporalAttentionLSTM
from app.inference.ordering import order_observations, raw_timestamp
from app.inference.risk import classify_risk, moderate_threshold

class PredictionEngine:
    def predict(self, time_series): raise NotImplementedError

def _row_values(row):
    vals=getattr(row,'values',None)
    if isinstance(vals,dict): return vals
    if isinstance(row,dict): return row.get('values',row)
    return {}

def _normalize(series, meta):
    # Missing measurements (None / absent) become NaN so that the training-set
    # imputation below is actually applied. Previously `... or 0` turned None
    # into 0, which was then z-scored as a physiologically impossible value.
    x=np.asarray([[np.nan if _row_values(row).get(f) is None else float(_row_values(row)[f]) for f in meta['features']] for row in series],dtype=np.float32)
    imp=np.asarray(meta['impute_values'],dtype=np.float32); mean=np.asarray(meta['mean'],dtype=np.float32); scale=np.asarray(meta['scale'],dtype=np.float32)
    x=np.where(np.isfinite(x),x,imp); return (x-mean)/np.where(scale==0,1,scale)

class TrainedModelPredictionEngine(PredictionEngine):
    def __init__(self, artifact_dir, model_name):
        self.dir=Path(artifact_dir); self.model_name=model_name
        with open(self.dir/'manifest.json', encoding='utf-8') as manifest_file:
            manifest=json.load(manifest_file)
        result=next(r for r in manifest['results'] if r['model'].lower().replace('-','_')==model_name.lower().replace('-','_'))
        self.version=result['version']; self.meta={'features':manifest['features'],'impute_values':manifest.get('preprocessing',{}).get('impute_values',[0]*len(manifest['features'])),'mean':manifest.get('preprocessing',{}).get('mean',[0]*len(manifest['features'])),'scale':manifest.get('preprocessing',{}).get('scale',[1]*len(manifest['features']))}
        self.threshold=result['metrics']['threshold']; self.kind=model_name.lower()
        if self.kind in ('logistic_regression','random_forest'):
            pack=joblib.load(self.dir/(self.kind+'.joblib')); self.model=pack['model']; self.meta.update({'impute_values':pack['impute_values'],'mean':pack['mean'],'scale':pack['scale']})
        elif self.kind in ('lstm','gru'):
            cls=LSTMClassifier if self.kind=='lstm' else GRUClassifier; ck=torch.load(self.dir/(self.kind+'.pt'),map_location='cpu',weights_only=False); self.model=cls(len(self.meta['features']),ck['hidden_size'],ck['num_layers'],ck['dropout']); self.model.load_state_dict(ck['state_dict'])
        else:
            ck=torch.load(self.dir/'lstm_attention.pt',map_location='cpu',weights_only=False); self.model=TemporalAttentionLSTM(len(self.meta['features']),ck['hidden_size'],ck['num_layers'],ck['dropout']); self.model.load_state_dict(ck['state_dict'])
        
        if hasattr(self.model,'eval'): self.model.eval()

    def predict(self,time_series):
        # Chronological order is enforced here (and validated for ALL observations): the models
        # consume the 12 most recent observations oldest->newest, as in training.
        ordered=order_observations(time_series)
        if len(ordered)<12: raise ValueError('At least 12 observations are required for trained inference')
        window=ordered[-12:]
        x=_normalize(window,self.meta)
        attention=[]
        if self.kind in ('logistic_regression','random_forest'):
            z=np.concatenate([x.mean(0),x.std(0),x[-1],(x[-1]-x[0])/11]).reshape(1,-1); p=float(self.model.predict_proba(z)[0,1]);
            engineered=[f'{f}__mean' for f in self.meta['features']]+[f'{f}__std' for f in self.meta['features']]+[f'{f}__last' for f in self.meta['features']]+[f'{f}__slope' for f in self.meta['features']]
            if self.kind=='logistic_regression':
                background=np.zeros((1,z.shape[1]),dtype=np.float32)
                explainer=shap.LinearExplainer(self.model,background)
                values=np.asarray(explainer.shap_values(z)).reshape(-1)
            else:
                explainer=shap.TreeExplainer(self.model)
                sv=explainer.shap_values(z)
                if isinstance(sv,list): values=np.asarray(sv[-1]).reshape(-1)
                else:
                    arr=np.asarray(sv)
                    values=arr.reshape(-1) if arr.ndim==1 else arr[0,:, -1] if arr.ndim==3 else arr[0]
            explanation=[{'feature':f,'shap_value':float(v)} for f,v in zip(engineered,values)]
            explanation_method='SHAP'
        else:
            xt=torch.tensor(x,dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                if self.kind=='lstm': logit=self.model(xt); p=float(torch.sigmoid(logit).item())
                elif self.kind=='gru': logit=self.model(xt); p=float(torch.sigmoid(logit).item())
                else: logit,w=self.model(xt,True); p=float(torch.sigmoid(logit).item()); attention=w.squeeze(0).tolist()
            explanation=[]
            explanation_method='temporal_attention' if self.kind=='lstm_attention' else 'SHAP unavailable for this model'
        return {'risk_score':p,'risk_level':classify_risk(p,self.threshold),'decision_threshold':self.threshold,'moderate_threshold':moderate_threshold(self.threshold),'window_start':raw_timestamp(window[0]),'window_end':raw_timestamp(window[-1]),'model_name':'LSTM-Attention' if self.kind=='lstm_attention' else self.kind.replace('_',' ').title(),'model_version':self.version,'feature_contributions':explanation,'explanation_method':explanation_method,'attention_weights':attention,'status':'EXPERIMENTAL','data_mode':'SYNTHETIC'}
