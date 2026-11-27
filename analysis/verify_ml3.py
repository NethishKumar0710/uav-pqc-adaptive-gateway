import warnings; warnings.filterwarnings("ignore")
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import ml_revision as M
    import eval_believable as EB
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
from train_uav_classifier import heldout_split
df,y,S,atk=M.df,M.y,2,M.atk
st=EB.stealthy_suspicious.values
def oof1(fac,X,seed=42):
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
    oof=np.full(len(y),-1);accs=[]
    for tr,te in cv.split(df,y,df.run_id.values):
        p=np.asarray(fac().fit(X.iloc[tr],y[tr]).predict(X.iloc[te])).astype(int).ravel(); oof[te]=p; accs.append((p==y[te]).mean())
    return oof,np.mean(accs),np.std(accs)
ALL=M.ALL
var={"deployed":(M.rf,M.X_ordinal(ALL)),
 "no latency":M.CANDIDATES["RF, no latency"],"no mode":M.CANDIDATES["RF, no mode features"],
 "no lat no mode":M.CANDIDATES["RF, no latency, no mode"],"one-hot 13":(M.rf,M.X_onehot(ALL)),
 "one-hot 10":M.CANDIDATES["RF, 10 features, one-hot"],"const removed 10":M.CANDIDATES["RF, 10 features (constants removed)"]}
for k,(fac,X) in var.items():
    o,a,s=oof1(fac,X)
    print(f"{k:18s} cv {a:.4f}±{s:.4f} stealthy {(o[st]==S).mean():.4f} FA_normal {(o[y==0]!=0).mean():.4f} attack_rec {(o[y==S]==S).mean():.4f}")
# held-out for one-hot 13 / const removed
tr,te=heldout_split(df)
for k in ["deployed","one-hot 13","const removed 10","one-hot 10"]:
    fac,X=var[k]; p=fac().fit(X.iloc[tr],y[tr]).predict(X.iloc[te])
    print(k,'heldout',round((p==y[te]).mean(),4),'spoof',round((p[atk[te]=="spoof"]==S).mean(),3))
# bootstrap (whole runs, within class), 5000 & shuffled labels for deployed
fac,X=var["deployed"]; o,_,_=oof1(fac,X)
runs=df.run_id.values; lab=df.label.values
R=pd.DataFrame(dict(run=runs,lab=lab,c=(o==y),sp=(atk=="spoof"),spc=(o==S)&(atk=="spoof")))
by=R.groupby('run').agg(lab=('lab','first'),n=('c','size'),c=('c','sum'),sp=('sp','sum'),spc=('spc','sum'))
rng=np.random.default_rng(42); accs=[];f1s=[];sps=[]
rows_by_run={r:np.where(runs==r)[0] for r in by.index}
for b in range(5000):
    pick=[]
    for L,g in by.groupby('lab'): pick+=list(rng.choice(g.index,len(g),replace=True))
    idx=np.concatenate([rows_by_run[r] for r in pick])
    accs.append((o[idx]==y[idx]).mean()); f1s.append(f1_score(y[idx],o[idx],average='macro'))
    spn=by.loc[pick,'sp'].sum()
    if spn: sps.append(by.loc[pick,'spc'].sum()/spn)
q=lambda a:np.percentile(a,[2.5,97.5]).round(4)
print('bootstrap acc',q(accs),'f1',q(f1s),'spoof',q(sps))
# held-out bootstrap
p=fac().fit(X.iloc[tr],y[tr]).predict(X.iloc[te]); rt=runs[te]; lt=lab[te]
hb=pd.DataFrame(dict(run=rt,lab=lt,c=(p==y[te]))).groupby('run').agg(lab=('lab','first'),n=('c','size'),c=('c','sum'))
a2=[]
for b in range(5000):
    pick=[]
    for L,g in hb.groupby('lab'): pick+=list(rng.choice(g.index,len(g),replace=True))
    a2.append(hb.loc[pick,'c'].sum()/hb.loc[pick,'n'].sum())
print('heldout bootstrap',q(a2))
# shuffled labels (run labels permuted), 5 times
rl=df.groupby('run_id').label.first()
sh=[]
for k in range(5):
    perm=pd.Series(np.random.default_rng(k).permutation(rl.values),index=rl.index)
    ys=df.run_id.map(perm).map({c:i for i,c in enumerate(M.CLASSES)}).values
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42); oo=np.full(len(y),-1)
    for a,bb in cv.split(df,ys,df.run_id.values): oo[bb]=fac().fit(X.iloc[a],ys[a]).predict(X.iloc[bb])
    sh.append((oo==ys).mean())
print('shuffled',np.round(sh,3))
