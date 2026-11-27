"""Export the revised model (RF, 10 per-second + 18 last-3-s features) to C, verify vs Python with g++."""
import os, json, shutil, numpy as np, pandas as pd
from datetime import datetime
import export_to_esp32 as E
from final_model import XT, y, df, FEATS, cats, make_model, CLASSES, T, BASE, TEMP
out_dir = "esp32/uav_classifier_v2"; os.makedirs(out_dir, exist_ok=True)
model = make_model("rf").fit(XT, y); py = model.predict(XT)
info = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "model": "Random Forest (15 trees, depth 6)",
        "feature_set": "base10_plus_last3s", "train_rows": int(len(df)), "train_runs": int(df.run_id.nunique())}
demo = []
for k, c in enumerate(CLASSES):
    idx = np.where((y == k) & (py == k))[0]; r = T.iloc[idx[len(idx) // 2]]
    demo.append((c, ",".join(str(r[f]) if f in E.CATEGORICAL else f"{float(r[f]):.6g}" for f in FEATS)))
hdr = os.path.join(out_dir, "uav_model.h")
E.write_header(model, "rf", FEATS, cats, hdr, info, demo)
agree, msg = E.try_compile_check(hdr, XT, py, "/tmp/chk"); print(msg)
src = open("esp32/uav_classifier/uav_classifier.ino").read().replace("#define MAX_LINE 256", "#define MAX_LINE 512")
src = src.replace(" *   297.73,58.8,1.5,5.08,0.02,9.18,0.0,0,0,0,ATTITUDE,LOITER,3D_FIX",
                  " *   (28 values: 10 per-second features, then mean/std/change over the last 3 s;\n"
                  " *    the Raspberry Pi computes the last-3-s values and sends them with each second)")
open(os.path.join(out_dir, "uav_classifier_v2.ino"), "w", newline="\n").write(src)
leaves = sum(e.get_n_leaves() for e in model.estimators_)
rep = {"c_vs_python": msg, "leaves": int(leaves), "header_kb": round(os.path.getsize(hdr) / 1024, 1),
       "n_features": len(FEATS), "features": FEATS}
json.dump(rep, open("results_rev/export_v2.json", "w"), indent=1); print(rep["leaves"], rep["header_kb"])
