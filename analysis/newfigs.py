import warnings; warnings.filterwarnings("ignore")
import io,contextlib,numpy as np,pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts(): 
    if 'Liberation' in f: fm.fontManager.addfont(f)
plt.rcParams.update({'font.family':'Liberation Serif','font.size':8,'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,'legend.fontsize':7.5,'axes.titlesize':8.5})
with contextlib.redirect_stdout(io.StringIO()):
    from export_to_esp32 import load_data, build_categories, encode, make_model, FEATURE_SETS, CLASSES
    from train_uav_classifier import heldout_split
DT,RF='#2a78d4','#ec6a35'
W=3.3
# ---- Fig A: model comparison (values from train_report.txt / believable_summary.txt, recomputed)
fig,ax=plt.subplots(figsize=(W,1.95))
cats=['Held-out\naccuracy','Held-out\nmacro-F1','5-fold\naccuracy','5-fold\nmacro-F1']
dt=[0.776,0.784,0.968,0.968]; dte=[0,0,0.033,0.034]
rf=[0.887,0.884,0.974,0.973]; rfe=[0,0,0.031,0.032]
x=np.arange(4); w=0.36
b1=ax.bar(x-w/2,dt,w,color=DT,label='Decision Tree')
b2=ax.bar(x+w/2,rf,w,color=RF,label='Random Forest')
ax.errorbar(x[2:]-w/2,dt[2:],yerr=dte[2:],fmt='none',ecolor='k',elinewidth=0.6,capsize=2)
ax.errorbar(x[2:]+w/2,rf[2:],yerr=rfe[2:],fmt='none',ecolor='k',elinewidth=0.6,capsize=2)
for bars,v,e in((b1,dt,dte),(b2,rf,rfe)):
    for b,vv,ee in zip(bars,v,e): ax.text(b.get_x()+b.get_width()/2,vv+ee+0.012,f'{vv:.3f}',ha='center',va='bottom',fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_ylim(0,1.15); ax.set_ylabel('Score')
ax.legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(0,1.13))
for s in('top','right'): ax.spines[s].set_visible(False)
plt.tight_layout(pad=0.3); plt.savefig('figA_model_comparison.png',dpi=300,facecolor='white'); plt.close()
# ---- Fig B: feature importances, models trained on the 47 training runs of the held-out split
df=load_data(); F=FEATURE_SETS['all']; X=encode(df,F,build_categories(df)); y=df.label.map({c:i for i,c in enumerate(CLASSES)}).values
tr,te=heldout_split(df)
imp={}
for k in('dt','rf'): imp[k]=pd.Series(make_model(k).fit(X.iloc[tr],y[tr]).feature_importances_,index=F)
order=imp['rf'].sort_values().index
fig,ax=plt.subplots(figsize=(W,2.6))
yy=np.arange(len(order)); h=0.38
ax.barh(yy+h/2,imp['dt'][order],h,color=DT,label='Decision Tree')
ax.barh(yy-h/2,imp['rf'][order],h,color=RF,label='Random Forest')
ax.set_yticks(yy); ax.set_yticklabels([o.replace('_','\\_') if False else o for o in order],fontsize=7)
ax.set_xlabel('Gini importance'); ax.legend(frameon=False,loc='lower right')
for s in('top','right'): ax.spines[s].set_visible(False)
plt.tight_layout(pad=0.3); plt.savefig('figB_feature_importance.png',dpi=300,facecolor='white'); plt.close()
print(pd.DataFrame(imp).round(3).sort_values('rf',ascending=False).to_string())
# ---- Fig C: ablations (RF, 5-fold by run; believable_summary.txt)
fig,ax=plt.subplots(figsize=(W,1.95))
lab=['All 13\n(deployed)','No\nlatency','No mode\nfeatures','No latency,\nno mode']
f1=[0.973,0.968,0.938,0.912]; f1e=[0.032,0.024,0.051,0.038]; st=[0.904,0.901,0.984,0.952]
x=np.arange(4); w=0.36
c1,c2='#3a5f8f','#9fbde0'
b1=ax.bar(x-w/2,f1,w,color=c1,yerr=f1e,error_kw=dict(lw=0.6,capsize=2),label='Macro-F1 (all windows)')
b2=ax.bar(x+w/2,st,w,color=c2,label='Recall on stealthy attacks')
for bars,v,e in((b1,f1,f1e),(b2,st,[0]*4)):
    for b,vv,ee in zip(bars,v,e): ax.text(b.get_x()+b.get_width()/2,vv+ee+0.012,f'{vv:.3f}',ha='center',va='bottom',fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0,1.15); ax.set_ylabel('Score')
ax.legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(0,1.13),fontsize=7)
for s in('top','right'): ax.spines[s].set_visible(False)
plt.tight_layout(pad=0.3); plt.savefig('figC_ablation.png',dpi=300,facecolor='white'); plt.close()
from PIL import Image
for f in['figA_model_comparison.png','figB_feature_importance.png','figC_ablation.png']: print(f,Image.open(f).size)
