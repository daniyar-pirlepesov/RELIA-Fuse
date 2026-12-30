"""Step 2(c): out-of-group posteriors from logistic regression instead of gradient boosting (same features, same folds).
usage: py s2_lr.py <ds>   (kits taken from syn_ci.csv) -> kits/lr_oof/oof_<ds>_<mods>.npy"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, time
ds = sys.argv[1]
os.environ["DS"] = ds
sys.path.insert(0, RELIA_ROOT + r"\IF_fusion\src")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from paths import ROOT
from model import SUB
from gen_feats import gen_features

OD = RELIA_ROOT + r"\kits\lr_oof"; os.makedirs(OD, exist_ok=True)
W = dict(np.load(os.path.join(ROOT, "data", SUB, "windows.npz") if SUB else os.path.join(ROOT, "data", "windows", "labelled_s10.npz")))
y, g = W["y"], W["cow"]; NG = int(g.max()) + 1; CL = np.unique(y)
K = pd.read_csv(os.path.join(ROOT, "results_red", "syn_ci.csv")); K = K[K.ds == ds]
sets = []
for kit in K.kit:
    S = kit.split(",")
    for s in [[m] for m in S] + [S]:
        if s not in sets:
            sets.append(s)
for mods in sets:
    f = os.path.join(OD, f"oof_{ds}_{'-'.join(mods)}.npy")
    if os.path.exists(f):
        continue
    t0 = time.time()
    X = gen_features(W, mods)
    X[~np.isfinite(X)] = np.nan
    keep = ~np.all(np.isnan(X), 0)
    X = X[:, keep]
    P = np.zeros((len(y), len(CL)))
    for c in range(NG):
        tr, te = g != c, g == c
        clf = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler(),
                            LogisticRegression(max_iter=500, C=1.0, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        p = np.full((te.sum(), len(CL)), 1e-6)
        p[:, np.searchsorted(CL, clf.classes_)] = clf.predict_proba(X[te])
        P[te] = p
    np.save(f, P)
    print(ds, "-".join(mods), X.shape, round(time.time() - t0, 1), "s", flush=True)
