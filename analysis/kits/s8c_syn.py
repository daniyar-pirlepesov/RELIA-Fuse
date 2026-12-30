"""Step 8(c), GBM part: Syn of a MmCows kit when each fold trains on only N cows (same cow draw as train_sub.py:
rng(1000*subseed + fold) chooses N of the 8 cows that are neither test nor validation cow). Several draws per N.
usage: py s8c_syn.py [kit]  -> kits/subsample_syn.csv (appends)"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, time
os.environ["DS"] = "mmcows"
sys.path.insert(0, RELIA_ROOT + r"\IF_fusion\src")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from paths import ROOT
from gen_feats import gen_features
from metrics import macro_f1

kit = sys.argv[1] if len(sys.argv) > 1 else "imu,head,baro,uwb,ntemp,ankle,cbt,thi"
S = kit.split(",")
W = np.load(os.path.join(ROOT, "data", "windows", "labelled_s10.npz"))
y, g = W["y"], W["cow"]; NG = int(g.max()) + 1; CL = np.unique(y)
Wd = {k: W[k] for k in sum([[m, m + "_m"] + ([m + "_age"] if m + "_age" in W.files else []) for m in S], [])}
X = {m: gen_features(Wd, [m]) for m in S}
X["joint"] = np.concatenate([X[m] for m in S], 1)
out = RELIA_ROOT + r"\kits\subsample_syn.csv"
for N in (4, 6, 8):
    for sub in range(5 if N < 8 else 1):
        t0 = time.time()
        P = {k: np.zeros((len(y), len(CL))) for k in X}
        for c in range(NG):
            va = (c + 1) % NG
            pool = np.array(sorted(set(range(NG)) - {c, va}))
            keep = np.random.default_rng(1000 * sub + c).choice(pool, N, replace=False)
            tr, te = np.isin(g, keep), g == c
            for k, Xk in X.items():
                clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
                clf.fit(Xk[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
                p = np.full((te.sum(), len(CL)), 1e-6); p[:, np.searchsorted(CL, clf.classes_)] = clf.predict_proba(Xk[te]); P[k][te] = p
        lp = sum(np.log(np.clip(P[m], 1e-6, 1)) for m in S)
        f = lambda Q: np.mean([macro_f1(y[g == c], CL[Q[g == c].argmax(1)]) for c in range(NG)])
        rec = dict(kit=kit, ntrain=N, subseed=sub, F_joint=f(P["joint"]), F_product=f(lp), syn=f(P["joint"]) - f(lp), sec=time.time() - t0)
        print(rec, flush=True)
        pd.DataFrame([rec]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
