import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import ml_revision as M   # re-uses data/candidates (prints its own summary first)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
names=["RF, 13 features (deployed)","RF, 10 features (constants removed)","RF + last-3-s features","LightGBM, 13 features"]
out=[]
for seed in range(10):
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
    F=list(cv.split(M.df,M.y,M.df.run_id.values))
    for n in names:
        fac,X=M.CANDIDATES[n]
        oof=np.full(len(M.y),-1)
        for tr,te in F:
            m=fac(); 
            if hasattr(m,'random_state'): m.set_params(random_state=seed)
            oof[te]=np.asarray(m.fit(X.iloc[tr],M.y[tr]).predict(X.iloc[te])).astype(int).ravel()
        k=M.metrics(M.y,oof)
        out.append(dict(seed=seed,model=n,acc=k['accuracy'],rec=k['susp_recall'],fa=k['false_alarm'],spoof=k['recall_spoof']))
o=pd.DataFrame(out)
print(o.groupby('model')[['acc','rec','fa','spoof']].agg(['mean','min','max']).round(4).to_string())
print((o.assign(ok=o.fa<=0.01).groupby('model').ok.mean()))
o.to_csv('results_rev/robustness_10seeds.csv',index=False)
