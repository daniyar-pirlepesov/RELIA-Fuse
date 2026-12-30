"""PAMAP2 GBM baseline (features + HistGradientBoosting), leave-one-subject-out on clean data."""
import os, json
import numpy as np, joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from paths import ROOT
from metrics import macro_f1
from p2_feats import p2_features
from gen_feats import gen_features
from model import DS, SUB, RUNS_DIR

W = dict(np.load(os.path.join(ROOT, "data", SUB, "windows.npz")))
X, y, g = (gen_features(W) if DS in ("mhealth", "dsads", "wisdm", "ufro") else p2_features(W)), W["y"], W["cow"]
od = os.path.join(ROOT, RUNS_DIR, "gbm"); os.makedirs(od, exist_ok=True)
res = []
for c in range(int(g.max()) + 1):
    tr, te = g != c, g == c
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
    clf.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
    joblib.dump(clf, os.path.join(od, f"gbm_f{c}.joblib"))
    res.append(macro_f1(y[te], clf.predict(X[te])))
    print(c, round(res[-1], 4), flush=True)
print("mean", np.mean(res))
json.dump(dict(f1=res, mean=float(np.mean(res))), open(os.path.join(od, "summary.json"), "w"))
