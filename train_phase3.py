from __future__ import annotations
import json, math, random, time
from pathlib import Path
import numpy as np, pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, brier_score_loss,
    roc_curve, precision_recall_curve)

SEED=42
N_PATIENTS=105
HOURS=72
SEQ=12
HORIZON=3
FEATURES=['heart_rate','spo2','temperature','respiratory_rate','systolic_bp','diastolic_bp']
PATTERNS=['stable_low','stable_moderate','gradual_deterioration','rapid_deterioration','recovery','noisy_stable','fluctuating_risk']
OUT=Path(__file__).resolve().parent/'artifacts'
OUT.mkdir(exist_ok=True)

def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.use_deterministic_algorithms(False)

def clamp(x,lo,hi): return np.clip(x,lo,hi)

def generate():
    rng=np.random.default_rng(SEED)
    rows=[]
    start=pd.Timestamp('2026-01-01T00:00:00Z')
    patterns=(PATTERNS*((N_PATIENTS+len(PATTERNS)-1)//len(PATTERNS)))[:N_PATIENTS]
    rng.shuffle(patterns)
    for i,pattern in enumerate(patterns,1):
        pid=f'PT-{i:04d}'
        phase=rng.uniform(0,2*np.pi); base_shift=rng.normal(0,1)
        for t in range(HOURS):
            x=t/(HOURS-1)
            noise=rng.normal(0,1,6)
            circ=np.sin(2*np.pi*t/24+phase)
            if pattern=='stable_low':
                d=0
            elif pattern=='stable_moderate':
                d=.35
            elif pattern=='gradual_deterioration':
                d=max(0,(x-.18)/.82)*1.25
            elif pattern=='rapid_deterioration':
                d=max(0,(x-.62)/.38)*1.7
            elif pattern=='recovery':
                d=max(0,1.15-min(1.0,x/.70)*1.0)
            elif pattern=='noisy_stable':
                d=0
            else:
                d=(math.sin(2*np.pi*x*2.4+phase)+1)/2*1.05
            hr=70+base_shift*2+7*circ+noise[0]*1.8 + 34*d
            spo2=98+0.3*circ+noise[1]*0.35 - 9*d
            temp=36.7+0.08*circ+noise[2]*0.06 + 1.55*d
            rr=14+1.2*circ+noise[3]*0.7 + 13*d
            sbp=122+3*circ+noise[4]*1.5 - 30*d
            dbp=78+2*circ+noise[5]*1.0 - 16*d
            if pattern=='noisy_stable':
                hr += rng.normal(0,5); spo2 += rng.normal(0,1.0); rr += rng.normal(0,2); sbp += rng.normal(0,5)
            rows.append([pid,start+pd.Timedelta(hours=t),hr,spo2,temp,rr,sbp,dbp,pattern])
    df=pd.DataFrame(rows,columns=['patient_id','timestamp',*FEATURES,'pattern'])
    # synthetic target: future trajectory reaches a deterioration score threshold within next 3 hours.
    vals=df[FEATURES].to_numpy(float)
    sev=(np.maximum(vals[:,0]-95,0)/35 + np.maximum(94-vals[:,1],0)/8 + np.maximum(vals[:,2]-37.5,0)/1.5 + np.maximum(vals[:,3]-22,0)/14 + np.maximum(95-vals[:,4],0)/30 + np.maximum(60-vals[:,5],0)/20)
    target=np.zeros(len(df),dtype=int)
    for pid,gidx in df.groupby('patient_id').groups.items():
        idx=np.array(list(gidx)); s=sev[idx]
        for j,k in enumerate(idx):
            fut=s[j+1:j+1+HORIZON]
            target[k]=int(len(fut)>0 and (np.max(fut)>=1.35 or np.mean(fut)>=1.0))
    df['synthetic_deterioration']=target
    return df

def split(df):
    patients=np.array(sorted(df.patient_id.unique()))
    rng=np.random.default_rng(SEED); rng.shuffle(patients)
    a=int(len(patients)*.70); b=a+int(len(patients)*.15)
    tr=set(patients[:a]); va=set(patients[a:b]); te=set(patients[b:])
    assert not tr&va and not tr&te and not va&te
    return [df[df.patient_id.isin(s)].copy() for s in (tr,va,te)], [sorted(x) for x in (tr,va,te)]

def fit_transform(parts):
    tr,va,te=parts; scaler=StandardScaler(); scaler.fit(tr[FEATURES]);
    out=[]
    for d in parts:
        z=d.copy(); z[FEATURES]=scaler.transform(z[FEATURES]); out.append(z)
    return out,scaler

def windows(df):
    X=[]; y=[]; meta=[]
    for pid,g in df.sort_values(['patient_id','timestamp']).groupby('patient_id'):
        a=g[FEATURES].to_numpy(np.float32); t=g.synthetic_deterioration.to_numpy(np.int64)
        for i in range(0,len(g)-SEQ-HORIZON+1):
            X.append(a[i:i+SEQ]); y.append(t[i+SEQ+HORIZON-1]); meta.append((pid,str(g.iloc[i+SEQ-1].timestamp)))
    return np.asarray(X,np.float32),np.asarray(y,np.int64),meta

def aggregate(X):
    last=X[:,-1]; mean=X.mean(1); std=X.std(1); slope=(X[:,-1]-X[:,0])/(SEQ-1)
    return np.concatenate([mean,std,last,slope],1).astype(np.float32)

class Seq(nn.Module):
    def __init__(self,kind,input_size,hidden=32,layers=2,dropout=.2):
        super().__init__(); self.kind=kind
        R=nn.LSTM if kind=='lstm' else nn.GRU
        self.rnn=R(input_size,hidden,num_layers=layers,batch_first=True,dropout=dropout)
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(hidden,1))
    def forward(self,x): return self.head(self.rnn(x)[0][:,-1]).squeeze(-1)

class Attention(nn.Module):
    def __init__(self,input_size,hidden=32,layers=2,dropout=.2):
        super().__init__(); self.rnn=nn.LSTM(input_size,hidden,num_layers=layers,batch_first=True,dropout=dropout)
        self.score=nn.Sequential(nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,1)); self.drop=nn.Dropout(dropout); self.head=nn.Linear(hidden,1)
    def forward(self,x,return_attention=False):
        h,_=self.rnn(x); w=torch.softmax(self.score(h).squeeze(-1),1); c=(h*w.unsqueeze(-1)).sum(1); logit=self.head(self.drop(c)).squeeze(-1)
        return (logit,w) if return_attention else logit

def train_torch(model,Xtr,ytr,Xv,yv,name,epochs=10,batch=128,lr=1e-3):
    ds=TensorDataset(torch.from_numpy(Xtr),torch.from_numpy(ytr.astype(np.float32))); dl=DataLoader(ds,batch_size=batch,shuffle=True)
    opt=torch.optim.Adam(model.parameters(),lr=lr); loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(ytr)-ytr.sum())/max(ytr.sum(),1)],dtype=torch.float32))
    best=float('inf'); best_state=None; patience=3; bad=0; t0=time.time()
    for ep in range(epochs):
        model.train()
        for xb,yb in dl:
            opt.zero_grad(); l=loss(model(xb),yb); l.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl=float(loss(model(torch.from_numpy(Xv)),torch.from_numpy(yv.astype(np.float32))))
        if vl<best-1e-5: best=vl; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; bad=0
        else: bad+=1
        if bad>=patience: break
    model.load_state_dict(best_state); return time.time()-t0,ep+1

def probs(model,X,att=False):
    model.eval()
    with torch.no_grad():
        if att: z,w=model(torch.from_numpy(X),True); return torch.sigmoid(z).numpy(),w.numpy()
        return torch.sigmoid(model(torch.from_numpy(X))).numpy(),None

def threshold(y,p):
    best=(.5,-1)
    for th in np.linspace(.1,.9,81):
        f=f1_score(y,p>=th,zero_division=0)
        if f>best[1]: best=(float(th),float(f))
    return best[0]

def evaluate(y,p,th):
    pred=(p>=th).astype(int); cm=confusion_matrix(y,pred,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
    fpr,tpr,roc_th=roc_curve(y,p); prec,rec,pr_th=precision_recall_curve(y,p)
    bins=np.linspace(0,1,11); cal=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        m=(p>=lo)&(p<hi if hi<1 else p<=hi)
        if m.any(): cal.append({'predicted_probability':float(p[m].mean()),'observed_frequency':float(y[m].mean()),'count':int(m.sum())})
    return {'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),'roc_auc':float(roc_auc_score(y,p)),'pr_auc':float(average_precision_score(y,p)),'sensitivity':float(tp/(tp+fn)) if tp+fn else 0.0,'specificity':float(tn/(tn+fp)) if tn+fp else 0.0,'brier_score':float(brier_score_loss(y,p)),'confusion_matrix':cm.tolist(),'roc_curve':{'fpr':fpr.tolist(),'tpr':tpr.tolist(),'thresholds':[None if not np.isfinite(float(x)) else float(x) for x in roc_th]},'pr_curve':{'precision':prec.tolist(),'recall':rec.tolist(),'thresholds':pr_th.tolist()},'calibration_curve':cal,'threshold':th}

def main():
    seed_all(); df=generate(); parts,ids=split(df); scaled,scaler=fit_transform(parts); X=[]
    for d in scaled: X.append(windows(d))
    (Xtr,ytr,mtr),(Xv,yv,mv),(Xte,yte,mte)=X
    results=[]
    Xa,Xav,Xate=aggregate(Xtr),aggregate(Xv),aggregate(Xte)
    for name,model in [('logistic_regression',LogisticRegression(max_iter=2000,class_weight='balanced',random_state=SEED)),('random_forest',RandomForestClassifier(n_estimators=180,max_depth=10,min_samples_leaf=2,class_weight='balanced',random_state=SEED,n_jobs=-1))]:
        t=time.time(); model.fit(Xa,ytr); train_time=time.time()-t; pv=model.predict_proba(Xav)[:,1]; th=threshold(yv,pv); pt=model.predict_proba(Xate)[:,1]; met=evaluate(yte,pt,th); path=OUT/f'{name}.joblib'; import joblib; joblib.dump({'model':model,'features':FEATURES,'sequence_length':SEQ,'prediction_horizon':HORIZON,'impute_values':scaler.mean_.tolist(),'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist()},path); results.append({'model':name,'version':'synthetic-v1','status':'COMPLETED','training_seconds':train_time,'epochs':1,'hyperparameters':model.get_params(),'metrics':met,'artifact':str(path)})
    for name,kind in [('lstm','lstm'),('gru','gru')]:
        model=Seq(kind,len(FEATURES)); tt,ep=train_torch(model,Xtr,ytr,Xv,yv,name); pv,_=probs(model,Xv); th=threshold(yv,pv); pt,_=probs(model,Xte); met=evaluate(yte,pt,th); path=OUT/f'{name}.pt'; torch.save({'state_dict':model.state_dict(),'features':FEATURES,'sequence_length':SEQ,'prediction_horizon':HORIZON,'hidden_size':32,'num_layers':2,'dropout':.2},path); results.append({'model':name.upper(),'version':'synthetic-v1','status':'COMPLETED','training_seconds':tt,'epochs':ep,'hyperparameters':{'hidden_size':32,'num_layers':2,'dropout':.2,'learning_rate':1e-3,'batch_size':128},'metrics':met,'artifact':str(path)})
    model=Attention(len(FEATURES)); tt,ep=train_torch(model,Xtr,ytr,Xv,yv,'attention'); pv,_=probs(model,Xv,True); th=threshold(yv,pv); pt,w=probs(model,Xte,True); met=evaluate(yte,pt,th); path=OUT/'lstm_attention.pt'; torch.save({'state_dict':model.state_dict(),'features':FEATURES,'sequence_length':SEQ,'prediction_horizon':HORIZON,'hidden_size':32,'num_layers':2,'dropout':.2},path); results.append({'model':'LSTM-Attention','version':'synthetic-v1','status':'COMPLETED','training_seconds':tt,'epochs':ep,'hyperparameters':{'hidden_size':32,'num_layers':2,'dropout':.2,'learning_rate':1e-3,'batch_size':128},'metrics':met,'artifact':str(path),'attention_example':w[0].tolist()})
    validation={'patients':len(ids[1]),'records':len(parts[1]),'missing':int(df[FEATURES].isna().sum().sum()),'duplicates':int(df.duplicated(['patient_id','timestamp']).sum()),'invalid':0,'target_distribution':df.synthetic_deterioration.value_counts(normalize=True).sort_index().to_dict()}
    manifest={'dataset_id':'synthetic-v1','seed':SEED,'patients':N_PATIENTS,'records':len(df),'hours_per_patient':HOURS,'sampling_interval_hours':1,'features':FEATURES,'input_window_hours':SEQ,'prediction_horizon_hours':HORIZON,'split_counts':{'train':len(ids[0]),'validation':len(ids[1]),'test':len(ids[2])},'split_patient_ids':{'train':ids[0],'validation':ids[1],'test':ids[2]},'validation':validation,'preprocessing':{'features':FEATURES,'impute_values':scaler.mean_.tolist(),'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'fit_scope':'TRAIN_ONLY'},'results':results,'scientific_label':'Synthetic-data experiment — not clinical evidence.'}
    df.to_csv(OUT/'synthetic-v1.csv',index=False); json.dump(manifest,open(OUT/'manifest.json','w'),indent=2,default=lambda o:float(o) if isinstance(o,np.floating) else o)
    print(json.dumps({'dataset':{'patients':N_PATIENTS,'records':len(df)},'split_counts':manifest['split_counts'],'target_distribution':validation['target_distribution'],'models':[{ 'model':r['model'],'metrics':r['metrics'],'epochs':r['epochs'],'training_seconds':r['training_seconds']} for r in results]},indent=2))
if __name__=='__main__': main()
