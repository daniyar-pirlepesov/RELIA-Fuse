"""for kits with M > 2, out-of-group HistGBM posteriors of 'all modalities except the best single one' (same settings as src/synergy.py).
Best single = highest single-modality out-of-group macro-F1 (per held-out unit, averaged). Uses results_red/oof_* when the subset is cached,
otherwise fits and saves to pid/oof/oof_<ds>_<mods>.npy (results_red is only read).
usage: py oof_others.py <ds>"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, time, json
ds = sys.argv[1]; os.environ["DS"] = ds
sys.path.insert(0, RELIA_ROOT + r"\IF_fusion\src")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from paths import ROOT
from gen_feats import gen_features
from metrics import macro_f1

SUBS = {"mmcows": None, "pamap2": "p2", "mhealth": "mh", "dsads": "ds", "wisdm": "wi", "ufro": "uf"}
RR = os.path.join(ROOT, "results_red"); OUT = RELIA_ROOT + r"\pid\oof"; os.makedirs(OUT, exist_ok=True)
s = SUBS[ds]
W = np.load(os.path.join(ROOT, "data", s, "windows.npz") if s else os.path.join(ROOT, "data", "windows", "labelled_s10.npz"))
y, g = W["y"], W["cow"]; CL = np.unique(y); NG = int(g.max()) + 1
K = pd.read_csv(RELIA_ROOT + r"\kits\kits53_export.csv"); K = K[(K.ds == ds) & (K.M > 2)]
f1 = lambda P: float(np.mean([macro_f1(y[g == c], CL[P[g == c].argmax(1)]) for c in range(NG)]))
log = []
for kit in K.kit:
    S = kit.split(",")
    sf = {m: f1(np.load(os.path.join(RR, f"oof_{ds}_{m}.npy"))) for m in S}
    best = max(sf, key=sf.get); oth = [m for m in S if m != best]
    name = f"oof_{ds}_{'-'.join(oth)}.npy"
    if os.path.exists(os.path.join(RR, name)) or os.path.exists(os.path.join(OUT, name)):
        src = "cached"; sec = 0.0
    else:
        t0 = time.process_time()
        Wd = {k: W[k] for k in sum([[m, m + "_m"] + ([m + "_age"] if m + "_age" in W.files else []) for m in oth], [])}
        X = np.concatenate([gen_features(Wd, [m]) for m in oth], 1)
        P = np.zeros((len(y), len(CL)))
        for c in range(NG):
            tr, te = g != c, g == c
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
            clf.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
            p = np.full((te.sum(), len(CL)), 1e-6); p[:, np.searchsorted(CL, clf.classes_)] = clf.predict_proba(X[te]); P[te] = p
        np.save(os.path.join(OUT, name), P); src = "fitted"; sec = time.process_time() - t0
    log.append(dict(ds=ds, kit=kit, best=best, best_f1=sf[best], others="-".join(oth), src=src, cpu_s=sec))
    print(log[-1], flush=True)
f = RELIA_ROOT + r"\pid\oof_others_log.csv"
pd.DataFrame(log).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
