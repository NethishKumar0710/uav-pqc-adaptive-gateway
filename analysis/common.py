"""Shared helpers for the revision analyses (same loader/encoding/model as the paper)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import StratifiedGroupKFold
from export_to_esp32 import (load_data, build_categories, encode, make_model, CLASSES,
                             FEATURE_SETS, SEED, NUMERIC, CATEGORICAL, KNOWN_CATEGORIES,
                             TRIM_START, TRIM_END)
import export_to_esp32 as E


def attack_type(run_id):
    last = run_id.split("_")[-1]
    return last if last in ("spoof", "mode", "flood", "mixed") else ""


def load_untrimmed():
    """Same cleaning as load_data(), but without dropping the first/last seconds."""
    old = (E.TRIM_START, E.TRIM_END)
    E.TRIM_START, E.TRIM_END = 0, 0
    try:
        df = E.load_data()
    finally:
        E.TRIM_START, E.TRIM_END = old
    df["pos"] = df.groupby("run_id").cumcount()
    df["n"] = df.groupby("run_id")["run_id"].transform("size")
    df["trimmed_out"] = (df.pos < TRIM_START) | (df.pos >= df.n - TRIM_END)
    return df


def folds(df, y):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(cv.split(df, y, df["run_id"].values))


def oof_predict(df, feats="all", kind="rf", untrimmed=None, proba=False):
    """Out-of-fold predictions with the paper's 5-fold run-grouped CV.
    If `untrimmed` is given, every row of each test run (incl. trimmed seconds) is predicted
    by the model of the fold that held that run out."""
    F = FEATURE_SETS[feats] if isinstance(feats, str) else feats
    cats = build_categories(df)
    X = encode(df, F, cats)
    y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
    oof = np.full(len(df), -1)
    P = np.zeros((len(df), 3))
    out_u = None
    if untrimmed is not None:
        Xu = encode(untrimmed, F, cats)
        out_u = np.full(len(untrimmed), -1)
        Pu = np.zeros((len(untrimmed), 3))
    for tr, te in folds(df, y):
        m = make_model(kind).fit(X.iloc[tr], y[tr])
        oof[te] = m.predict(X.iloc[te])
        P[te] = m.predict_proba(X.iloc[te])
        if untrimmed is not None:
            runs = set(df.iloc[te].run_id)
            mask = untrimmed.run_id.isin(runs).values
            out_u[mask] = m.predict(Xu[mask])
            Pu[mask] = m.predict_proba(Xu[mask])
    if proba:
        return oof, P, (out_u, Pu if untrimmed is not None else None)
    return oof, out_u
