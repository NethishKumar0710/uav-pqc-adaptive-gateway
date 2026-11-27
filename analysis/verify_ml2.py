import warnings; warnings.filterwarnings("ignore")
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import ml_revision as M
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score
df,y,S,atk=M.df,M.y,2,M.atk
for n in ["Threshold rules (3 rules)","LightGBM, 13 features","XGBoost, 13 features","RF + last-3-s features"]:
    fac,X=M.CANDIDATES[n]; res=[]
    for s in range(10):
        cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=s)
        oof=np.full(len(y),-1)
        for tr,te in cv.split(df,y,df.run_id.values):
            m=fac()  # model seed fixed (42)
            oof[te]=np.asarray(m.fit(X.iloc[tr],y[tr]).predict(X.iloc[te])).astype(int).ravel()
        res.append(((oof==y).mean(),(oof[atk=="spoof"]==S).mean()))
    r=np.array(res); print(n,'pooled acc mean %.4f min %.4f max %.4f spoof %.4f'%(r[:,0].mean(),r[:,0].min(),r[:,0].max(),r[:,1].mean()))
