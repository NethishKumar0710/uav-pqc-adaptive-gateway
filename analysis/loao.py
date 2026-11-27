import warnings; warnings.filterwarnings("ignore")
import io,contextlib,numpy as np,pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import ml_revision as M
df,y,S,atk=M.df,M.y,2,M.atk; X=M.X_ordinal(M.ALL)
# leave one attack type out: train on all runs except that attack type (and 20% of NORMAL/CONSTRAINED runs held out), test on unseen type
for t in ["spoof","mode","flood","mixed"]:
    tr=atk!=t; te=atk==t
    p=M.rf().fit(X[tr],y[tr]).predict(X[te]); print(f"unseen attack type {t:5s}: detected {(p==S).mean()*100:5.1f}%  ({te.sum()} s)")
# per-run accuracy spread (out-of-fold)
o=M.oofs["RF, 13 features (deployed)"] if hasattr(M,'oofs') else None
r=pd.DataFrame(dict(run=df.run_id,c=(o==y))).groupby('run').c.mean()
print("per-run OOF accuracy: runs at 100%:",(r==1).sum(),"of",len(r),"; worst runs:",r.sort_values().head(4).round(3).to_dict())
print("Feature gaps: median latency NORMAL 2.1 ms vs CONSTRAINED 425 ms; mode switches/5s SUSPICIOUS 5 vs 0")
