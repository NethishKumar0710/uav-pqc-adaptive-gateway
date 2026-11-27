Verification of the revised manuscript against the recorded data (27 Nov 2026)
Copy these .py files into C:\uav_eval_v2 (next to export_to_esp32.py, train_uav_classifier.py,
eval_believable.py and the data\ folder), then:  pip install lightgbm xgboost
  verify_t5.py        Table V (class medians / 90th percentiles, r = 0.80)
  verify_ml3.py       Tables VI and IX (ablations, one-hot, bootstrap 5,000, held-out bootstrap, shuffled labels)
  verify_shuf.py      shuffled-label check with macro-F1
  verify_ml.py        Table VIII / Table VI, 10 repeated partitions (seeds 0-9) -> verify_10part.csv
  ml_revision.py      comparison models, detection delay (needs common.py)
  cv.py + drv.c       C header vs Python forest on all 3,141 rows (gcc drv.c -o drv; ./drv)
  policy_docx3.py     Table XIII / Fig. 7 workload model (set SD=prev1). Needs results_rev/untrimmed_oof_labels_regen.csv,
                      produced by oof_predict(df, untrimmed=load_untrimmed()) in common.py
  loao.py             per-run accuracy and leave-one-attack-type-out test (Section VI-E)
  newfigs.py          Figs. 5, 8 and 9 (model comparison, feature importance, ablation)
