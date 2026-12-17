"""Baseline B1: hand-crafted features + HistGradientBoosting, leave-one-cow-out, clean data."""
import os, json, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from data import ROOT, CLASS_NAMES
from metrics import macro_f1
import joblib
from feats import window_features

W = dict(np.load(os.path.join(ROOT, "data", "windows", "labelled_s10.npz")))
X, y, cow = window_features(W), W["y"], W["cow"]
print("X", X.shape, flush=True)
res, pred = [], np.zeros_like(y)
for c in range(10):
    t = time.time()
    tr, te = cow != c, cow == c
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
    clf.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
    p = clf.predict(X[te]); pred[te] = p
    os.makedirs(os.path.join(ROOT, "runs", "gbm"), exist_ok=True)
    joblib.dump(clf, os.path.join(ROOT, "runs", "gbm", f"gbm_f{c}.joblib"))
    np.save(os.path.join(ROOT, "runs", "gbm", f"test_clean_f{c}.npy"), clf.predict_proba(X[te]))
    res.append(dict(cow=c, f1=macro_f1(y[te], p),
                    bacc=balanced_accuracy_score(y[te], p)))
    print(res[-1], round(time.time() - t), "s", flush=True)
pc = f1_score(y, pred, average=None, labels=range(7))
out = dict(model="GBM-features", macro_f1_mean=float(np.mean([r["f1"] for r in res])),
           macro_f1_sd=float(np.std([r["f1"] for r in res])), pooled_macro_f1=float(f1_score(y, pred, average="macro")),
           per_class=dict(zip(CLASS_NAMES, map(float, pc))), folds=res)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "results", "gbm_clean.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "folds"}, indent=1))

