"""Detection-delay check for the attack runs (reviewer comment N1, Sec. VI-E).
Reproduces the out-of-fold labels of the deployed RF (matches the paper confusion matrix),
finds the first second with visible injected traffic in each attack run, and reports the delay.
Run inside C:\\uav_data:  python detection_delay_check.py"""
import pandas as pd,numpy as np,sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix
import os
H=os.path.dirname(os.path.abspath(__file__))
D=next(p for p in [os.path.join(H,'data'),os.path.join(H,'..','data'),H] if os.path.exists(os.path.join(p,'suspicious_auto_20261027_152330.csv')))+os.sep
OUT=os.path.join(H,'..','results','revision','detection_delay_table.csv') if os.path.isdir(os.path.join(H,'..','results','revision')) else D+'detection_delay_table.csv'
fs=['normal_auto_20261027_135638.csv','normal_auto_20261027_142026.csv','constrained_auto_20261027_135638.csv','constrained_auto_20261027_142026.csv','suspicious_auto_20261027_152330.csv']
df=pd.concat([pd.read_csv(D+f) for f in fs],ignore_index=True)
df['label']=df.label.str.strip().str.upper()
df=df.sort_values(['run_id','timestamp']).reset_index(drop=True)
df['pos']=df.groupby('run_id').cumcount(); df['n']=df.groupby('run_id').run_id.transform('size')
num=['packet_rate_hz','packet_size_bytes','latency_ms','packet_loss_pct','vehicle_speed_mps','altitude_m','altitude_change_mps','mode_switches_last_5s','auth_failure_flag','anomaly_score']
cat=['packet_type','flight_mode','gps_status']
tr=df[(df.pos>=4)&(df.pos<df.n-2)]
X=df[num].copy()
for c in cat:
    cl=sorted(tr[c].astype(str).unique())+['UNKNOWN']
    X[c]=df[c].astype(str).map(lambda v:cl.index(v) if v in cl else cl.index('UNKNOWN'))
print(len(df),len(tr))
classes=['CONSTRAINED','NORMAL','SUSPICIOUS']
res={}
for shuffle in [True,False]:
  try:
    sgk=StratifiedGroupKFold(5,shuffle=shuffle,random_state=42 if shuffle else None)
  except Exception as e: print(e);continue
  pred=pd.Series(index=df.index,dtype=object)
  for a,b in sgk.split(X.loc[tr.index],tr.label,tr.run_id):
    trr=tr.index[a]; test_runs=set(tr.run_id.iloc[b])
    m=RandomForestClassifier(n_estimators=15,max_depth=6,min_samples_leaf=5,random_state=42).fit(X.loc[trr],df.label[trr])
    idx=df.index[df.run_id.isin(test_runs)]
    pred[idx]=m.predict(X.loc[idx])
  cm=confusion_matrix(tr.label,pred[tr.index],labels=['NORMAL','CONSTRAINED','SUSPICIOUS'])
  print('shuffle',shuffle);print(cm)
  res[shuffle]=pred
df['pred_T']=res[True]; df['pred_F']=res.get(False)



def evid(d):
    ds=d.vehicle_speed_mps.diff().abs(); da=d.altitude_m.diff().abs()
    g=d.gps_status.ne(d.gps_status.shift()) & d.pos.gt(0)
    r=pd.DataFrame({'mode':d.mode_switches_last_5s>0,'size':d.packet_size_bytes<57.0,'rate':d.packet_rate_hz>331.3,
                    'dspeed':ds>5,'dalt':da>5,'gps':g})
    return r
# false-trigger rate of rule on non-attack runs
na=df[df.label!='SUSPICIOUS']
fp=pd.concat([evid(d) for _,d in na.groupby('run_id')]).any(axis=1)
print('rule fires on non-attack seconds: %.1f%% ; per-criterion:'%(100*fp.mean()))
print(pd.concat([evid(d) for _,d in na.groupby('run_id')]).mean().round(3).to_dict())
rows=[]
for r,d in df[df.label=='SUSPICIOUS'].groupby('run_id',sort=False):
    d=d.sort_values('pos'); e=evid(d).any(axis=1).values
    on=int(np.argmax(e)) if e.any() else None
    s=(d.pred_T=='SUSPICIOUS').values; det=int(np.argmax(s))
    typ=r.split('_')[-1]; i=int(r.split('_')[-2])
    early=int(s[:on].sum()) if on else 0
    rows.append(dict(run=i,type=typ,onset=on,first_S=det,delay=det-on,flags_before_onset=early,first5=''.join('S' if x else '.' for x in s[:6])))
t=pd.DataFrame(rows).sort_values('run');print(t.to_string(index=False))
print(t.groupby('type')[['first_S','delay']].agg(['median','max']))
print('all: first_S median',t.first_S.median(),'max',t.first_S.max(),'| delay median',t.delay.median(),'max',t.delay.max(),'min',t.delay.min())
t.to_csv(OUT,index=False)
