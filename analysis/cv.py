import io,contextlib,numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    from export_to_esp32 import load_data, build_categories, encode, make_model, FEATURE_SETS, CLASSES
df=load_data(); F=FEATURE_SETS['all']; cats=build_categories(df); X=encode(df,F,cats)
y=df.label.map({c:i for i,c in enumerate(CLASSES)}).values
m=make_model('rf').fit(X,y); p=m.predict(X)
np.savetxt('X.txt',X.values.astype(np.float32),fmt='%.9g',delimiter=' ')
np.savetxt('py.txt',p,fmt='%d')
print('leaves',sum(e.get_n_leaves() for e in m.estimators_))
