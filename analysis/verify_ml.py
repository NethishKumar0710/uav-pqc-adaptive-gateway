import warnings; warnings.filterwarnings("ignore")
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import ml_revision as M
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
from train_uav_classifier import heldout_split
df,y,S=M.df,M.y,2
atk=M.atk
stealthy=((df.label=="SUSPICIOUS")&(df.mode_switches_last_5s==0)&(~df.flight_mode.isin(["UNKNOWN"]))).values
R={}
def run_oof(fac,X,seed):
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
    oof=np.full(len(y),-1); accs=[];f1s=[]
    for tr,te in cv.split(df,y,df.run_id.values):
        m=fac()
        if hasattr(m,'set_params') and 'random_state' in m.get_params(): m.set_params(random_state=seed)
        p=np.asarray(m.fit(X.iloc[tr],y[tr]).predict(X.iloc[te])).astype(int).ravel()
        oof[te]=p; accs.append(accuracy_score(y[te],p)); f1s.append(f1_score(y[te],p,average='macro'))
    return oof,np.mean(accs),np.std(accs),np.mean(f1s),np.std(f1s)
# Table VIII: 10 partitions, seeds 0-9
names=["Threshold rules (3 rules)","Decision Tree, 13 features","RF, 13 features (deployed)","LightGBM, 13 features","XGBoost, 13 features","RF + last-3-s features","RF, no mode features"]
rows=[]
for n in names:
    fac,X=M.CANDIDATES[n]
    for s in range(10):
        oof,a,_,f,_=run_oof(fac,X,s)
        rows.append(dict(model=n,seed=s,acc=a,f1=f,spoof=(oof[atk=="spoof"]==S).mean(),
            fa_normal=(oof[y==0]!=0).mean(), fa_susp=(oof[y!=S]==S).mean(), rec=(oof[y==S]==S).mean()))
T=pd.DataFrame(rows); T.to_csv('verify_10part.csv',index=False)
g=T.groupby('model').agg(['mean','min','max']).round(4)
print(g[['acc','f1','spoof','fa_normal','rec']].to_string())
