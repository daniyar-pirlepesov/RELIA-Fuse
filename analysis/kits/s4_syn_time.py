"""Step 4(a): wall time to compute Syn for one kit from scratch on CPU (features + leave-one-group-out HistGBM for
every single modality and for the joint model, exactly as synergy.py; nothing is cached or written to results_red).
usage: py s4_syn_time.py <ds> <kit>"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, time, json
ds, kit = sys.argv[1], sys.argv[2]
os.environ["DS"] = ds
sys.path.insert(0, RELIA_ROOT + r"\IF_fusion\src")
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from paths import ROOT
from model import SUB
from gen_feats import gen_features
from metrics import macro_f1

t_load = time.perf_counter()
W = dict(np.load(os.path.join(ROOT, "data", SUB, "windows.npz") if SUB else os.path.join(ROOT, "data", "windows", "labelled_s10.npz")))
y, g = W["y"], W["cow"]; NG = int(g.max()) + 1; CL = np.unique(y)
t0 = time.perf_counter()


def oof(mods):
    X = gen_features(W, mods); P = np.zeros((len(y), len(CL)))
    for c in range(NG):
        tr, te = g != c, g == c
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
        clf.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
        p = np.full((te.sum(), len(CL)), 1e-6); p[:, np.searchsorted(CL, clf.classes_)] = clf.predict_proba(X[te]); P[te] = p
    return P


S = kit.split(",")
Pj = oof(S); Ps = [oof([m]) for m in S]
lp = sum(np.log(np.clip(p, 1e-6, 1)) for p in Ps)
f = lambda P: np.mean([macro_f1(y[g == c], CL[P[g == c].argmax(1)]) for c in range(NG)])
syn = f(Pj) - f(lp)
t1 = time.perf_counter()
print(json.dumps(dict(ds=ds, kit=kit, n_windows=len(y), groups=NG, syn=syn, seconds_syn=t1 - t0, seconds_load=t0 - t_load,
                      threads=os.cpu_count())))
