import warnings; warnings.filterwarnings("ignore")
import io,contextlib,numpy as np,pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import ml_revision as M
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
df,y=M.df,M.y; fac,X=M.rf,M.X_ordinal(M.ALL)
rl=df.groupby('run_id').label.first(); out=[]
for k in range(5):
    perm=pd.Series(np.random.default_rng(k).permutation(rl.values),index=rl.index)
    ys=df.run_id.map(perm).map({c:i for i,c in enumerate(M.CLASSES)}).values
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42); oo=np.full(len(y),-1)
    for a,b in cv.split(df,ys,df.run_id.values): oo[b]=fac().fit(X.iloc[a],ys[a]).predict(X.iloc[b])
    out.append(((oo==ys).mean(),f1_score(ys,oo,average='macro')))
print(np.round(out,3))
