"""Pre-training redundancy / complementarity index of a sensor kit, from cheap feature models (no fusion model needed).

For a kit S (list of modalities): leave-one-group-out HistGBM macro-F1 with all of S (F_all) and with each single
modality m in S (F_m). Complementarity gain  C(S) = F_all(S) - max_m F_m;  mean single-modality ratio
rho(S) = mean_m F_m / F_all(S).  Pre-registered hypothesis: Dempster combination of modality opinions (TMC) beats
attention fusion when C is small (modalities redundant), and loses when C is large (modalities complementary).

usage: DS=pamap2 python redundancy.py "hand,chest,ankle,hr,temp" "hand,ankle" ...
Appends to results_red/redundancy.csv (singles are cached per dataset)."""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from paths import ROOT
from metrics import macro_f1
from model import DS, SUB
from gen_feats import gen_features

W = dict(np.load(os.path.join(ROOT, "data", SUB, "windows.npz") if SUB else os.path.join(ROOT, "data", "windows", "labelled_s10.npz")))
y, g = W["y"], W["cow"]
NG = int(g.max()) + 1
OD = os.path.join(ROOT, "results_red"); os.makedirs(OD, exist_ok=True)
CACHE = os.path.join(OD, f"single_{DS}.json")
single = json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def loso_f1(mods):
    X = gen_features(W, mods)
    res = []
    for c in range(NG):
        tr, te = g != c, g == c
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
        clf.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
        res.append(macro_f1(y[te], clf.predict(X[te])))
    return float(np.mean(res)), res


rows = []
for kit in sys.argv[1:]:
    S = kit.split(",")
    for m in S:
        if m not in single:
            single[m] = loso_f1([m])[0]
            json.dump(single, open(CACHE, "w"), indent=1)
            print(DS, "single", m, round(single[m], 4), flush=True)
    fa, per = loso_f1(S)
    Fm = [single[m] for m in S]
    rows.append(dict(ds=DS, kit=kit, n_mod=len(S), F_all=fa, F_best_single=max(Fm), F_mean_single=float(np.mean(Fm)),
                     C=fa - max(Fm), rho=float(np.mean(Fm)) / fa, singles=json.dumps(dict(zip(S, Fm)))))
    print(rows[-1], flush=True)
f = os.path.join(OD, "redundancy.csv")
pd.DataFrame(rows).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
